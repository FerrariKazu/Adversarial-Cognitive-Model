"""Carrying a run from one Kaggle session to the next.

A Kaggle session's ``/kaggle/working`` is gone when the session ends; what survives is the notebook's saved *output*, which the next session attaches
as a read-only input (``/kaggle/input/<output>/...``).  Nothing can be resumed in place from a read-only input, so a hand-over has two halves:

``seal``     last act of a session.  It does NOT copy anything (the run directory and the feature cache already live in the working directory, and a
             second copy would eat the 20 GiB output limit).  It removes regenerable files, checks the size against the cap, and writes
             ``<base>/rhan_state/<run>.json``: the identity of the run, the status of every stage, and the size and SHA-256 of every file the next
             session needs.  The file carries its own digest, so an edited state file is detected.
``restore``  first act of the next session (it also leaves a copy of the state file in the destination, so ``verify`` works there).  It reads that state file from the attached input, checks that every listed file is there with the right
             size BEFORE copying anything, copies each file through a temporary name, re-hashes the copy, and verifies the whole destination at the
             end.  It refuses to continue a *different* experiment in a directory that already holds one (run identity), skips files that are already
             present and identical (so an interrupted restore can simply be run again), and never deletes anything.

The state file vouches for file CONTENT (a bit flip, a truncated upload, a swapped checkpoint), not for provenance: whoever can edit the output can edit the
state file too.  The run's own manifests and ``verify-artifacts`` remain the audit of what the run claims.

Nothing here reads a file's meaning: stages, manifests and checkpoints stay the business of ``rhan.orchestration`` and ``rhan.training``; resuming the
interrupted stage itself is ``StageTrainer``'s job, from the rolling checkpoints this module carries over unchanged.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from ..core.errors import IntegrityError, ResumeError
from ..core.hashing import atomic_write_text, sha256_bytes, sha256_file
from ..storage.base import StorageCapExceeded

STATE_DIR = "rhan_state"
STATE_FORMAT = "rhan-state/1"
DEFAULT_CAP_GIB = 18.0                               # of Kaggle's ~20 GiB output limit: headroom for the notebook's own files and the state file
MAX_SEARCH_DEPTH = 4                                 # how deep below an attached input to look for ``rhan_state/`` (outputs are attached under varying prefixes)

#: files a manifest never references and a stage re-creates on demand: removed first when the output is over its cap (patterns on the path relative to the run)
REGENERABLE = ("export/*", "*/__pycache__/*", "__pycache__/*", "*.tmp", "*.tmp.*", "*/.*.tmp*", ".*.tmp*")


class StateError(IntegrityError):
    """The hand-over state is missing, edited, incomplete or does not match the files."""


# ---------------------------------------------------------------------------------------------------------------------- inventory
def _files(root: Path) -> Iterator[Tuple[str, Path]]:
    """(posix path relative to ``root``, path) of every regular file below ``root``, in sorted order.  Symbolic links are neither followed nor listed."""
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not (Path(dirpath) / d).is_symlink())
        for n in sorted(filenames):
            p = Path(dirpath) / n
            if p.is_symlink() or not p.is_file():
                continue
            yield p.relative_to(root).as_posix(), p


def _matches(rel: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(rel, p) for p in patterns)


def _size(root: Path) -> int:
    return sum(p.stat().st_size for _, p in _files(root))


def _utc(ts: Optional[float] = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _rel(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError as e:
        raise StateError(f"{path} is not inside the base directory {base}: a hand-over state describes files relative to one base (the attached output root)") from e


def safe_name(name: str) -> str:
    """A run name as a file stem (the name itself stays in the state's identity)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._") or "run"


def state_path(base: str | Path, run_name: str) -> Path:
    return Path(base) / STATE_DIR / f"{safe_name(run_name)}.json"


def _digest(state: Dict[str, Any]) -> str:
    core = {k: v for k, v in state.items() if k != "state_digest"}
    return sha256_bytes(json.dumps(core, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))[:32]


def load_state(path: str | Path) -> Dict[str, Any]:
    """Read a state file and check its own digest."""
    p = Path(path)
    try:
        st = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise StateError(f"state file {p} is unreadable: {type(e).__name__}: {e}") from e
    if not isinstance(st, dict) or st.get("format") != STATE_FORMAT:
        raise StateError(f"{p} is not a {STATE_FORMAT} state file")
    if st.get("state_digest") != _digest(st):
        raise StateError(f"{p}: the state file was edited after it was written (its digest does not match its content)")
    return st


# ---------------------------------------------------------------------------------------------------------------------- seal
@dataclass
class SealReport:
    state_file: Path
    run_name: str
    n_files: int
    total_bytes: int
    working_bytes: int
    removed: List[str] = field(default_factory=list)
    seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {"state_file": str(self.state_file), "run_name": self.run_name, "n_files": self.n_files, "total_bytes": self.total_bytes,
                "working_bytes": self.working_bytes, "removed": self.removed, "seconds": round(self.seconds, 2)}


def _read_run(run_dir: Path) -> Dict[str, Any]:
    p = run_dir / "RUN.json"
    try:
        run = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise StateError(f"{run_dir} has no readable RUN.json: only a run that has started can be sealed ({type(e).__name__}: {e})") from e
    if not run.get("config_hash") or run.get("seed") is None:
        raise StateError(f"{p} carries no run identity (config_hash / seed)")
    return run


def _stage_table(run_dir: Path) -> Dict[str, str]:
    from ..orchestration.context import STAGE_ORDER, RunLayout
    lay = RunLayout(run_dir)
    return {s: lay.status(s).value for s in STAGE_ORDER}


def seal(base: str | Path, run_dir: str | Path, cache_dir: Optional[str | Path] = None, *, cap_gib: float = DEFAULT_CAP_GIB, session_index: Optional[int] = None,
         remove_regenerable: bool = True, progress: Optional[Callable[[str], None]] = None) -> SealReport:
    """Describe what the next session needs and check that it fits.  ``base`` is the directory that will be attached next time (``/kaggle/working``);
    ``run_dir`` and ``cache_dir`` must be inside it.  Raises ``StorageCapExceeded`` (and writes nothing) when the output is still over ``cap_gib`` after the
    regenerable files are gone: nothing that a manifest references is ever removed."""
    t0 = time.time()
    base, run_dir = Path(base), Path(run_dir)
    cache = Path(cache_dir) if cache_dir else None
    run = _read_run(run_dir)
    roots = {"run": run_dir, **({"cache": cache} if cache is not None else {})}
    for r in roots.values():
        _rel(r, base)                                                                       # inside the base, or an error now rather than at restore time
    removed: List[str] = []
    cap = int(cap_gib * (1 << 30))
    if remove_regenerable:
        working = _size(base)
        if working > cap:
            for name, root in roots.items():
                for rel, p in list(_files(root)):
                    if _matches(rel, REGENERABLE):
                        removed.append(_rel(p, base))
                        p.unlink()
    working = _size(base)
    if working > cap:
        sizes = sorted(((_size(c), c.name) for c in base.iterdir() if c.is_dir()), reverse=True)[:5]
        raise StorageCapExceeded(f"the output is {working / (1 << 30):.1f} GiB, over the {cap_gib:g} GiB cap, after removing {len(removed)} regenerable file(s); "
                                 f"largest directories: " + ", ".join(f"{n} {s / (1 << 30):.1f} GiB" for s, n in sizes) +
                                 ".  Nothing a manifest references is removed automatically: shrink the run (fewer sequences, a smaller patch grid) or move the feature cache to a Kaggle dataset")
    by_path: Dict[str, Dict[str, Any]] = {}                                                 # keyed by path: roots may overlap (a cache inside the run, or the base itself)
    state_rel = f"{STATE_DIR}/"
    for name, root in roots.items():
        for rel, p in _files(root):
            brel = _rel(p, base)
            if brel in by_path or brel.startswith(state_rel) or _matches(rel, REGENERABLE):
                continue
            by_path[brel] = {"path": brel, "bytes": p.stat().st_size, "sha256": sha256_file(p)}
            if progress and len(by_path) % 200 == 0:
                progress(f"hashed {len(by_path)} files")
    entries = [by_path[k] for k in sorted(by_path)]
    st: Dict[str, Any] = {"format": STATE_FORMAT, "run_name": safe_name(run.get("name") or run_dir.name), "run_dir": _rel(run_dir, base),
                          "cache_dir": None if cache is None else _rel(cache, base), "created_at": _utc(), "session_index": session_index,
                          "identity": {"config_hash": run["config_hash"], "seed": run["seed"], "name": run.get("name")}, "stages": _stage_table(run_dir),
                          "n_files": len(entries), "total_bytes": int(sum(e["bytes"] for e in entries)), "files": entries}
    st["state_digest"] = _digest(st)
    out = state_path(base, st["run_name"])
    atomic_write_text(out, json.dumps(st, indent=1, sort_keys=True, allow_nan=False))
    return SealReport(out, st["run_name"], len(entries), st["total_bytes"], _size(base), removed, time.time() - t0)


# ---------------------------------------------------------------------------------------------------------------------- find / verify / restore
@dataclass
class StateCandidate:
    state_file: Path
    base: Path                                       # the directory the paths in the state file are relative to
    run_name: str
    created_at: str
    session_index: Optional[int]
    stages: Dict[str, str]
    valid: bool
    problem: str = ""
    run_dir: str = ""                                # where the run lives, relative to ``base`` (``rhan_runs/<directory name>``): what a notebook matches on


def find_states(input_root: str | Path, max_depth: int = MAX_SEARCH_DEPTH) -> List[StateCandidate]:
    """Every ``rhan_state/*.json`` below the attached inputs (a depth-limited search), newest first.  Unreadable or edited files are listed with ``valid=False``
    and the reason, never skipped silently."""
    root = Path(input_root)
    out: List[StateCandidate] = []
    if not root.is_dir():
        return out

    def walk(d: Path, depth: int) -> None:
        try:
            kids = sorted(c for c in d.iterdir() if c.is_dir() and not c.is_symlink())
        except OSError:
            return
        for c in kids:
            if c.name == STATE_DIR:
                for f in sorted(c.glob("*.json")):
                    try:
                        st = load_state(f)
                        out.append(StateCandidate(f, d, st["run_name"], st["created_at"], st.get("session_index"), st.get("stages", {}), True, run_dir=str(st.get("run_dir", ""))))
                    except StateError as e:
                        out.append(StateCandidate(f, d, f.stem, "", None, {}, False, str(e)))
            elif depth < max_depth:
                walk(c, depth + 1)
    walk(root, 1)
    return sorted(out, key=lambda c: (c.valid, c.created_at), reverse=True)


def verify_state(base: str | Path, state: Dict[str, Any] | str | Path, *, check_hashes: bool = True) -> Dict[str, Any]:
    """Compare the files under ``base`` with a state.  -> {"ok", "missing", "wrong_size", "mismatched", "n_checked"}."""
    st = state if isinstance(state, dict) else load_state(state)
    base = Path(base)
    missing, wrong_size, mismatched = [], [], []
    for e in st["files"]:
        p = base / e["path"]
        if not p.is_file():
            missing.append(e["path"])
        elif p.stat().st_size != e["bytes"]:
            wrong_size.append(e["path"])
        elif check_hashes and sha256_file(p) != e["sha256"]:
            mismatched.append(e["path"])
    return {"ok": not (missing or wrong_size or mismatched), "missing": missing, "wrong_size": wrong_size, "mismatched": mismatched, "n_checked": len(st["files"])}


@dataclass
class RestoreReport:
    run_name: str
    run_dir: Path
    copied: int
    skipped: int
    bytes_copied: int
    stages: Dict[str, str]
    seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {"run_name": self.run_name, "run_dir": str(self.run_dir), "copied": self.copied, "skipped": self.skipped, "bytes_copied": self.bytes_copied,
                "stages": self.stages, "seconds": round(self.seconds, 2)}


def restore(source_base: str | Path, dest_base: str | Path, run_name: Optional[str] = None, *, progress: Optional[Callable[[str], None]] = None) -> RestoreReport:
    """Copy a sealed run from an attached output into a writable base, verified.  See the module docstring for what is and is not guaranteed."""
    t0 = time.time()
    src, dst = Path(source_base), Path(dest_base)
    sdir = src / STATE_DIR
    names = sorted(p.stem for p in sdir.glob("*.json")) if sdir.is_dir() else []
    if run_name is None:
        if len(names) != 1:
            raise StateError(f"{src} holds {len(names)} sealed run(s) ({names}): pass the run name" if names else f"{src} holds no sealed run ({sdir} is missing or empty)")
        run_name = names[0]
    st = load_state(state_path(src, run_name))
    bad = verify_state(src, st, check_hashes=False)                                          # cheap checks first: nothing is copied from an incomplete source
    if bad["missing"] or bad["wrong_size"]:
        raise StateError(f"the attached output is incomplete for run {run_name!r}: {len(bad['missing'])} file(s) missing (e.g. {bad['missing'][:3]}), "
                         f"{len(bad['wrong_size'])} with the wrong size (e.g. {bad['wrong_size'][:3]}); nothing was copied")
    dest_run = dst / st["run_dir"]
    old = dest_run / "RUN.json"
    if old.exists():
        have = _read_run(dest_run)
        want = st["identity"]
        if have.get("config_hash") != want["config_hash"] or have.get("seed") != want["seed"]:
            raise ResumeError(f"{dest_run} already holds a different experiment (config_hash {have.get('config_hash')} / seed {have.get('seed')} there, "
                              f"{want['config_hash']} / {want['seed']} in the sealed state): restoring would mix two runs; use another directory")
    copied = skipped = nbytes = 0
    for i, e in enumerate(st["files"]):
        s, d = src / e["path"], dst / e["path"]
        if d.is_file() and d.stat().st_size == e["bytes"] and sha256_file(d) == e["sha256"]:
            skipped += 1
            continue
        d.parent.mkdir(parents=True, exist_ok=True)
        tmp = d.with_name(f".{d.name}.restore{os.getpid()}")
        try:
            shutil.copyfile(s, tmp)
            if sha256_file(tmp) != e["sha256"]:
                raise StateError(f"{e['path']}: the attached file does not match the sealed hash (corrupted or replaced after sealing); nothing further was copied")
            os.replace(tmp, d)
        finally:
            tmp.unlink(missing_ok=True)
        copied += 1
        nbytes += e["bytes"]
        if progress and (i + 1) % 100 == 0:
            progress(f"restored {i + 1}/{len(st['files'])} files")
    final = verify_state(dst, st)
    if not final["ok"]:
        raise StateError(f"the restored run does not match its sealed state: {final}")
    atomic_write_text(state_path(dst, run_name), state_path(src, run_name).read_text(encoding="utf-8"))          # the record of what was restored: ``verify`` works on the destination too
    return RestoreReport(run_name, dest_run, copied, skipped, nbytes, st.get("stages", {}), time.time() - t0)


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Hand a run over between Kaggle sessions: seal at the end of one, restore at the start of the next")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seal", help="write the hand-over state of a run (nothing is copied)")
    s.add_argument("--base", required=True, help="the directory saved as the notebook output (/kaggle/working)")
    s.add_argument("--run-dir", required=True)
    s.add_argument("--cache-dir", default=None)
    s.add_argument("--cap-gib", type=float, default=DEFAULT_CAP_GIB)
    r = sub.add_parser("restore", help="copy a sealed run from an attached output into the working directory, verified")
    r.add_argument("--source", required=True, help="the attached output root (/kaggle/input/<notebook output>)")
    r.add_argument("--dest", required=True, help="the working directory (/kaggle/working)")
    r.add_argument("--run-name", default=None)
    f = sub.add_parser("find", help="list sealed runs under the attached inputs")
    f.add_argument("--input-root", default="/kaggle/input")
    v = sub.add_parser("verify", help="re-hash a restored or sealed run against its state file")
    v.add_argument("--base", required=True)
    v.add_argument("--run-name", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "seal":
            print(json.dumps(seal(a.base, a.run_dir, a.cache_dir, cap_gib=a.cap_gib, progress=print).to_dict(), indent=1))
        elif a.cmd == "restore":
            print(json.dumps(restore(a.source, a.dest, a.run_name, progress=print).to_dict(), indent=1))
        elif a.cmd == "find":
            for c in find_states(a.input_root):
                print(f"{'ok ' if c.valid else 'BAD'} {c.run_name:<28} {c.created_at}  session {c.session_index}  {c.base}  {c.problem}")
        else:
            res = verify_state(a.base, state_path(a.base, a.run_name))
            print(json.dumps(res, indent=1))
            return 0 if res["ok"] else 2
    except (StateError, ResumeError, StorageCapExceeded) as e:
        print(f"ERROR: {e}", file=__import__("sys").stderr)
        return 2
    return 0
