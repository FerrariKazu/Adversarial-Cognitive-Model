"""The few helpers the twelve notebooks share, so that a notebook cell is one readable line and the logic behind it is tested code.

A notebook never reimplements anything: ``cli`` runs the same ``python -m rhan.orchestration.cli`` command a shell would (the notebook prints it first), the
inspection helpers read the stage manifests the pipeline wrote, and ``hand_over`` / ``restore_previous`` are ``rhan.kaggle.checkpoint_manager``.

Two profiles, both complete pipelines:

``smoke``   ``configs/integrated/smoke_cpu.yaml``: a synthetic fixture, a CPU, minutes.  It proves the machinery and carries no scientific weight (scope
            ``smoke``; its gate reports never count as evidence).
``kaggle``  ``configs/integrated/kaggle_t4x2.yaml``: real data you attached, the pinned frozen encoder, 2 x T4, a session budget with a clean stop.  Needs
            ``data_root``, ``encoder_weights_file`` and ``encoder_weights_sha256`` from you (this code never downloads datasets or weights).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..core.errors import ConfigError
from .environment_check import KaggleEnv, detect, suggest_paths

EXIT_MEANING = {0: "done", 1: "failed (read the message above and the stage's log.jsonl)", 2: "blocked by design or invalid configuration (the message says which)",
                75: "paused cleanly at the session limit: hand the run over (cell below), then `resume` in the next session; nothing is lost", 130: "interrupted"}
WITH_CONFIG = {"preflight", "audit-data", "extract-features", "train", "evaluate"}              # commands whose parser takes --config / --set
WITH_RUN_ONLY = {"resume", "status", "validate", "export", "verify-artifacts"}                   # commands that read the run's own run_config.json
PROFILES = {"smoke": "configs/integrated/smoke_cpu.yaml", "kaggle": "configs/integrated/kaggle_t4x2.yaml"}


@dataclass
class Workspace:
    repo: Path
    profile: str
    config: Path
    run_dir: Path
    base: Path
    env: KaggleEnv
    name: str
    overrides: List[str] = field(default_factory=list)
    session_hours: Optional[float] = None

    def command(self, command: str, *args: str) -> List[str]:
        """The argv of one orchestrator command for this workspace (what a shell would run)."""
        argv = ["python", "-m", "rhan.orchestration.cli", command]
        if command in WITH_CONFIG:
            argv += ["--config", str(self.config.relative_to(self.repo) if self.config.is_relative_to(self.repo) else self.config), "--run-dir", str(self.run_dir)]
            for o in self.overrides:
                argv += ["--set", o]
        elif command in WITH_RUN_ONLY:
            argv += ["--run-dir", str(self.run_dir)]
        else:
            raise ConfigError(f"unknown orchestrator command {command!r}")
        if command in ("train", "resume") and self.session_hours:
            argv += ["--max-session-hours", f"{self.session_hours:g}"]
        return argv + [str(a) for a in args]

    def stage_config(self, stage_id: str) -> Dict[str, Any]:
        from ..orchestration.cli import apply_overrides
        from ..orchestration.configs import RunConfig
        cfg = RunConfig.from_dict(apply_overrides(RunConfig.from_file(self.config).to_dict(), list(self.overrides)))
        return json.loads(json.dumps(cfg.stage_config(stage_id).to_dict(), default=list))


def find_repo(start: Optional[str | Path] = None, root: str | Path = "/kaggle") -> Path:
    """The directory holding ``rhan/`` (``RHAN_COMPLETE_V2.1`` or the legacy ``RHAN_COMPLETE_V1``): the working directory, its parents, then the usual Kaggle places."""
    cands: List[Path] = []
    if start:
        cands.append(Path(start))
    here = Path.cwd().resolve()
    for name in ("RHAN_COMPLETE_V2.1", "RHAN_COMPLETE_V1"):
        cands += [here, *here.parents, Path(root) / "working" / name]
        if (Path(root) / "input").is_dir():
            cands += sorted(Path(root).glob(f"input/*/{name}"))
    cands += sorted(Path(root).glob("input/*")) if (Path(root) / "input").is_dir() else []
    for c in cands:
        if (c / "rhan" / "__init__.py").is_file() and (c / "configs").is_dir():
            return c
    raise ConfigError("cannot find the RHAN_COMPLETE_V1 directory (also tried RHAN_COMPLETE_V2.1): the one holding rhan/ and configs/; attach it as a Kaggle dataset, or `cd` into it")


def workspace(profile: str = "smoke", name: Optional[str] = None, *, base: Optional[str | Path] = None, root: str | Path = "/kaggle", repo: Optional[str | Path] = None,
              environ: Optional[Mapping[str, str]] = None, data_root: Optional[str] = None, encoder_weights_file: Optional[str] = None,
              encoder_weights_sha256: Optional[str] = None, session_hours: Optional[float] = None, extra_overrides: Sequence[str] = ()) -> Workspace:
    """Where this notebook's run lives and which configuration it uses.  ``base`` (default ``/kaggle/working`` on Kaggle, else ``<repo>/.rhan_notebooks``)
    is the directory saved as the notebook's output: the run directory and the feature cache are inside it, so they are saved and can be handed over."""
    if profile not in PROFILES:
        raise ConfigError(f"profile must be one of {sorted(PROFILES)} (got {profile!r})")
    env_map = os.environ if environ is None else environ
    repo_p = find_repo(repo, root)
    env = detect(root, env_map)
    if base is None and env_map.get("RHAN_NB_BASE"):
        base = env_map["RHAN_NB_BASE"]
    base_p = Path(base) if base is not None else (env.working if env.on_kaggle else repo_p / ".rhan_notebooks")
    name = name or ("smoke" if profile == "smoke" else "rhan-kaggle")
    over: List[str] = []
    if profile == "kaggle":
        paths = suggest_paths(env, name)
        over += [f"data.cache_root={base_p / 'feature_cache'}", f"data.data_root={data_root or paths['data_root']}"]
        if encoder_weights_file:
            over.append(f"data.encoder_weights_file={encoder_weights_file}")
        if encoder_weights_sha256:
            over.append(f"data.encoder_weights_sha256={encoder_weights_sha256}")
        session_hours = 5.0 if session_hours is None else session_hours
    over += list(extra_overrides)
    return Workspace(repo_p, profile, repo_p / PROFILES[profile], base_p / "rhan_runs" / name, base_p, env, name, over, session_hours)


def cli(ws: Workspace, command: str, *args: str, show: bool = True) -> int:
    """Run one orchestrator command as a subprocess, stream its output, say what the exit code means, return it."""
    argv = ws.command(command, *args)
    if show:
        print("$ " + " ".join(argv))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ws.repo) + os.pathsep + env.get("PYTHONPATH", "")
    run = [sys.executable if a == "python" else a for a in argv]
    proc = subprocess.Popen(run, cwd=str(ws.repo), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="")
    code = proc.wait()
    if show:
        print(f"\nexit code {code}: {EXIT_MEANING.get(code, 'see the message above')}")
    return code


def run_stages(ws: Workspace, upto: str, only: Optional[Sequence[str]] = None, force: bool = False) -> int:
    """``train --upto <stage>`` (every earlier stage that is not DONE runs first; DONE ones are skipped), or ``train --stages ...`` when ``only`` is given."""
    extra = ["--stages", ",".join(only)] if only else ["--upto", upto]
    return cli(ws, "train", *extra, *(["--force"] if force else []))


# ---------------------------------------------------------------------------------------------------------------------- reading a run
def manifest(ws: Workspace, stage_id: str) -> Optional[Dict[str, Any]]:
    from ..orchestration.context import RunLayout
    return RunLayout(ws.run_dir).load_manifest(stage_id)


def status(ws: Workspace) -> str:
    from ..orchestration.context import STAGE_NAMES, RunLayout
    if not (ws.run_dir / "stages").exists():
        return f"no run at {ws.run_dir} yet"
    lay = RunLayout(ws.run_dir)
    rows = [f"{sid}  {STAGE_NAMES[sid]:<26} {lay.status(sid).value}" for sid in STAGE_NAMES]
    return "\n".join(rows)


def _clip(v: Any, n: int = 700) -> str:
    s = json.dumps(v, default=str, sort_keys=True)
    return s if len(s) <= n else s[:n] + f" ... (+{len(s) - n} chars; the full value is in the manifest)"


def show_manifest(ws: Workspace, stage_id: str, keys: Sequence[str] = ("status", "scope", "blocked_reason", "invariants", "metrics", "claims", "notes")) -> None:
    """What a stage says about itself, and nothing more: its measurements, invariants, claims and notes.  A claim here is a statement about THIS run at THIS scope."""
    m = manifest(ws, stage_id)
    if m is None:
        print(f"{stage_id}: no manifest yet (status: not run)")
        return
    print(f"== {stage_id} {m.get('stage_name', '')}  digest {m.get('digest')}  resumed={m.get('resumed')}")
    for k in keys:
        if m.get(k) not in (None, {}, [], ""):
            print(f"  {k}: {_clip(m[k])}")


def require(ws: Workspace, *stage_ids: str) -> bool:
    """True when every listed stage is DONE; otherwise prints which are not and how to produce them (the notebooks do not silently run earlier stages)."""
    from ..orchestration.context import RunLayout, StageStatus
    if not (ws.run_dir / "stages").exists():
        print(f"no run at {ws.run_dir}: run the earlier notebooks first (or the run-upstream cell of this one)")
        return False
    lay = RunLayout(ws.run_dir)
    bad = {s: lay.status(s).value for s in stage_ids if lay.status(s) != StageStatus.DONE}
    if bad:
        print(f"not DONE: {bad}.  Run the earlier notebooks, or the run cell of this notebook (it first runs every earlier stage that is not DONE).")
    return not bad


# ---------------------------------------------------------------------------------------------------------------------- hand-over between sessions
def restore_previous(ws: Workspace) -> Optional[Any]:
    """At the start of a session: if an earlier session's output is attached under ``/kaggle/input`` and this run directory is empty, restore it (verified)."""
    from .checkpoint_manager import find_states, restore
    if (ws.run_dir / "RUN.json").exists():
        print(f"{ws.run_dir} already holds a run: nothing to restore")
        return None
    # A state is matched on WHERE the run lives (``rhan_runs/<RUN_NAME>``), not on the run's identity name: that is the configuration's name, which differs from the
    # directory name the notebooks choose.
    want = ws.run_dir.relative_to(ws.base).as_posix()
    found = [c for c in find_states(ws.env.input) if c.valid and c.run_dir == want]
    if not found:
        others = sorted({c.run_dir for c in find_states(ws.env.input) if c.valid})
        print("no sealed earlier session for this run is attached: this is a first session" + (f" (attached states are for {others}, not {want!r}: use the same RUN_NAME)" if others else ""))
        return None
    c = found[0]
    rep = restore(c.base, ws.base, c.run_name, progress=print)
    print(f"restored run {rep.run_name!r}: {rep.copied} files copied, {rep.skipped} already present; stages {rep.stages}")
    return rep


def hand_over(ws: Workspace, cap_gib: float = 18.0) -> Optional[Any]:
    """At the end of a session: write the hand-over state.  Save the notebook (Save Version > Save & Run All, or the output of this session) and attach that output
    to the next session's notebook as an input."""
    from .checkpoint_manager import seal
    if not (ws.run_dir / "RUN.json").exists():
        print("no run to hand over yet")
        return None
    cache = Path(ws.base / "feature_cache")
    rep = seal(ws.base, ws.run_dir, cache if cache.exists() else None, cap_gib=cap_gib)
    print(f"sealed {rep.n_files} files ({rep.total_bytes / 2 ** 20:.1f} MiB) -> {rep.state_file}; output total {rep.working_bytes / 2 ** 30:.2f} GiB of {cap_gib:g}")
    return rep


# ---------------------------------------------------------------------------------------------------------------------- more reading helpers
def outputs(ws: Workspace, stage_id: str) -> None:
    """The files a stage recorded in its manifest (name, size); the manifest holds each file's SHA-256."""
    from ..orchestration.context import RunLayout
    m = manifest(ws, stage_id)
    if m is None:
        print(f"{stage_id}: no manifest yet")
        return
    d = RunLayout(ws.run_dir).stage_dir(stage_id)
    rows = [(n, (d / n).stat().st_size if (d / n).is_file() else None) for n in sorted(m.get("outputs", {}))]
    print(f"{stage_id}: {len(rows)} recorded output file(s) in {d}")
    for n, sz in rows:
        print(f"  {n:<44} " + (f"{sz / 1024:10.1f} KiB" if sz is not None else "   (missing: verify-artifacts will say so)"))


def show_gates(ws: Workspace, stage_id: str) -> None:
    """The gate measurements a stage attached to its manifest.  At smoke scope, or without a final-test look, these are DEVELOPMENT measurements, not evidence."""
    m = manifest(ws, stage_id) or {}
    g = (m.get("metrics") or {}).get("gates")
    if not g:
        print(f"{stage_id}: no gate measurements attached")
        return
    for k, v in sorted(g.items()):
        print(f"  gate {k}: {_clip(v, 500)}")


def show_metric(ws: Workspace, stage_id: str, *path: str, max_chars: int = 3000) -> None:
    """One value out of a stage manifest's ``metrics`` (``show_metric(ws, "S9", "causal")``); says so when the stage or the key is not there."""
    m = manifest(ws, stage_id)
    if m is None:
        print(f"{stage_id}: no manifest yet")
        return
    v: Any = m.get("metrics") or {}
    for k in path:
        if not isinstance(v, dict) or k not in v:
            print(f"{stage_id}: metrics has no {'.'.join(path)!r}")
            return
        v = v[k]
    print(f"{stage_id} metrics.{'.'.join(path)}: {_clip(v, max_chars)}")


def show_json(path: str | Path, keys: Optional[Sequence[str]] = None, max_chars: int = 1500) -> None:
    p = Path(path)
    if not p.is_file():
        print(f"{p} does not exist (yet)")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    if keys and isinstance(d, dict):
        d = {k: d[k] for k in keys if k in d}
    print(_clip(d, max_chars))


def show_blockers() -> None:
    from ..evaluation.blockers import BLOCKERS
    for k, v in BLOCKERS.items():
        print(f"{k}: {v}")
