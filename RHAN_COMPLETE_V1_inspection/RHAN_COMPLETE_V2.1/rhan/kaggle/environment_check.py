"""What a Kaggle notebook looks like to this code, and the checks that only make sense there.

The general checks (python, packages, GPUs with an NCCL / fp16 smoke test, RAM, run-directory identity, data paths, encoder pin, determinism) are
``rhan.orchestration.preflight`` and are reused here unchanged; this module adds what is specific to a notebook that will be stopped and restarted:

* where things are (``/kaggle/working`` is writable and capped, ``/kaggle/input`` is read-only, ``/kaggle/temp`` is scratch) and what is attached;
* whether a run from an EARLIER session is attached as an input (``rhan_state/``), so the notebook knows to ``restore`` before ``resume``;
* whether the session budget leaves working time after the safety margin;
* whether a Hugging Face token is available (presence only; the value is never read into a report).

Everything takes the Kaggle root as a parameter (``/kaggle`` by default), so the same code is exercised on any machine with a mock directory tree.  What
this cannot see from inside a notebook: Kaggle's own wall-clock limit, the weekly GPU quota, and whether the internet switch is on beyond a connection test.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..core.errors import ConfigError
from ..orchestration.preflight import FAIL, KAGGLE_WORKING_CAP_GIB, OK, SKIP, WARN, Check, PreflightReport, check_gpus, check_network, check_ram
from .artifact_storage import get_secret
from .checkpoint_manager import DEFAULT_CAP_GIB, STATE_DIR, find_states
from .session_manager import resolve_budget

KAGGLE_ROOT = "/kaggle"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
SCAN_LIMIT = 50_000                                                       # files looked at per input (a cap: the report says when it was reached)


@dataclass(frozen=True)
class KaggleEnv:
    root: Path
    on_kaggle: bool
    run_type: str                                                         # $KAGGLE_KERNEL_RUN_TYPE as given ("" when unset): recorded, not interpreted

    @property
    def working(self) -> Path:
        return self.root / "working"

    @property
    def input(self) -> Path:
        return self.root / "input"

    @property
    def temp(self) -> Path:
        return self.root / "temp"

    @property
    def runs_dir(self) -> Path:
        return self.working / "rhan_runs"

    @property
    def cache_dir(self) -> Path:
        return self.working / "feature_cache"


def detect(root: str | Path = KAGGLE_ROOT, environ: Optional[Mapping[str, str]] = None) -> KaggleEnv:
    """A Kaggle notebook has ``$KAGGLE_KERNEL_RUN_TYPE`` and a ``/kaggle/working`` directory; either is enough to take the paths seriously."""
    env = os.environ if environ is None else environ
    r = Path(root)
    run_type = str(env.get("KAGGLE_KERNEL_RUN_TYPE", ""))
    return KaggleEnv(r, bool(run_type) or (r / "working").is_dir(), run_type)


# ---------------------------------------------------------------------------------------------------------------------- inputs
@dataclass
class InputDataset:
    name: str
    path: Path
    n_files: int
    n_images: int
    bytes: int
    truncated: bool                                                       # the scan stopped at SCAN_LIMIT files: the counts are lower bounds
    has_state: bool                                                       # a sealed earlier session (``rhan_state/``) is attached here

    def kind(self) -> str:
        if self.has_state:
            return "rhan-state"
        if self.n_images and self.n_images >= 0.5 * max(self.n_files, 1):
            return "images"
        return "empty" if not self.n_files else "other"

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "path": str(self.path), "kind": self.kind(), "n_files": self.n_files, "n_images": self.n_images, "bytes": self.bytes,
                "truncated": self.truncated}


def _scan(root: Path, limit: int = SCAN_LIMIT) -> Dict[str, Any]:
    n = imgs = size = 0
    has_state = False
    truncated = False
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        if STATE_DIR in dirnames:
            has_state = True
        for f in filenames:
            n += 1
            if f.lower().endswith(IMAGE_SUFFIXES):
                imgs += 1
            try:
                size += os.stat(os.path.join(dirpath, f)).st_size
            except OSError:
                pass
            if n >= limit:
                truncated = True
                break
        if truncated:
            break
    return {"n_files": n, "n_images": imgs, "bytes": size, "truncated": truncated, "has_state": has_state}


def list_inputs(env: KaggleEnv, limit: Optional[int] = None) -> List[InputDataset]:
    """Everything attached under ``/kaggle/input`` (one entry per top-level directory), with a bounded scan of each."""
    if not env.input.is_dir():
        return []
    out = []
    for d in sorted(c for c in env.input.iterdir() if c.is_dir()):
        out.append(InputDataset(d.name, d, **_scan(d, limit or SCAN_LIMIT)))
    return out


def suggest_paths(env: KaggleEnv, run_name: str = "rhan-kaggle") -> Dict[str, str]:
    """Runtime paths for a notebook: the run directory and the feature cache in ``working`` (so both are saved as the notebook's output), scratch in ``temp``.
    ``data_root`` is filled in only when exactly one attached input looks like an image dataset; otherwise it stays an explicit placeholder that preflight rejects."""
    imgs = [d for d in list_inputs(env) if d.kind() == "images"]
    return {"run_dir": str(env.runs_dir / run_name), "cache_root": str(env.cache_dir), "work_root": str(env.temp / "rhan"),
            "data_root": str(imgs[0].path) if len(imgs) == 1 else "/kaggle/input/REPLACE-WITH-YOUR-CO3D-DATASET"}


def runtime_overrides(env: KaggleEnv, run_name: str = "rhan-kaggle") -> List[str]:
    """``--set`` strings for the runtime-only fields (none of them is part of a run's identity)."""
    p = suggest_paths(env, run_name)
    return [f"data.cache_root={p['cache_root']}", f"data.data_root={p['data_root']}"]


# ---------------------------------------------------------------------------------------------------------------------- checks
def _used_gib(path: Path) -> float:
    return sum(os.stat(os.path.join(d, f)).st_size for d, _, fs in os.walk(path, followlinks=False) for f in fs if not os.path.islink(os.path.join(d, f))) / 2 ** 30


def check_working(env: KaggleEnv, cap_gib: float = DEFAULT_CAP_GIB) -> Check:
    w = env.working
    if not w.is_dir():
        return Check("working_dir", FAIL, f"{w} does not exist")
    probe = w / f".rhan_write_probe{os.getpid()}"
    try:
        probe.write_text("x", encoding="utf-8")
        probe.unlink()
    except OSError as e:
        return Check("working_dir", FAIL, f"{w} is not writable: {e}")
    used = _used_gib(w)
    st = FAIL if used >= cap_gib else (WARN if used >= 0.75 * cap_gib else OK)
    return Check("working_dir", st, f"{used:.2f} GiB used of the {cap_gib:g} GiB this project allows (Kaggle's own output limit is ~{KAGGLE_WORKING_CAP_GIB:g} GiB): "
                                    f"everything in {w} is saved as the notebook's output", True, {"used_gib": round(used, 3), "cap_gib": cap_gib})


def check_inputs(env: KaggleEnv) -> Check:
    ins = list_inputs(env)
    if not ins:
        return Check("inputs", WARN if env.on_kaggle else SKIP, f"nothing attached under {env.input}: add the image dataset, the DINOv2 weights and (to resume) the earlier output",
                     False)
    desc = "; ".join(f"{d.name} [{d.kind()}, {d.n_files}{'+' if d.truncated else ''} files, {d.bytes / 2 ** 30:.2f} GiB]" for d in ins)
    return Check("inputs", OK, desc, False, {"inputs": [d.to_dict() for d in ins]})


def check_previous_state(env: KaggleEnv) -> Check:
    found = find_states(env.input)
    if not found:
        return Check("previous_state", SKIP, "no sealed earlier session attached (first session, or the earlier output was not attached as an input)", False)
    ok = [c for c in found if c.valid]
    bad = [c for c in found if not c.valid]
    if not ok:
        return Check("previous_state", FAIL, f"{len(bad)} state file(s) attached but none is usable: {bad[0].problem}", True)
    c = ok[0]
    done = sum(v == "DONE" for v in c.stages.values())
    return Check("previous_state", OK if not bad else WARN,
                 f"run {c.run_name!r} sealed {c.created_at} (session {c.session_index}), {done}/{len(c.stages)} stages DONE, in {c.base}: `restore` it, then `resume`"
                 + (f"; {len(bad)} unusable state file(s) ignored" if bad else ""), False, {"base": str(c.base), "run_name": c.run_name, "stages": c.stages})


def check_session_budget(hours: Optional[float] = None, safety_minutes: Optional[float] = None, cfg: Any = None, environ: Optional[Mapping[str, str]] = None) -> Check:
    try:
        mx, safety = resolve_budget(hours, safety_minutes, cfg, environ)
    except ConfigError as e:
        return Check("session_budget", FAIL, str(e))
    work = (mx - safety) / 3600.0
    st = OK if work >= 1.0 else WARN
    return Check("session_budget", st, f"{mx / 3600:g} h budget, {safety / 60:g} min safety margin -> stages stop cleanly after {work:.2f} h of work; keep the budget below YOUR "
                                       f"Kaggle session limit by at least the margin (not readable from here)", True, {"budget_h": mx / 3600, "safety_min": safety / 60})


def check_hf_token(env: KaggleEnv, environ: Optional[Mapping[str, str]] = None) -> Check:
    have = get_secret("HF_TOKEN", environ, try_kaggle=env.on_kaggle) is not None
    return Check("hf_token", OK if have else SKIP, "an HF_TOKEN is available (value not read into this report)" if have else
                 "no HF_TOKEN: nothing will be mirrored to Hugging Face (the notebook output is still saved)", False)


def check_environment(root: str | Path = KAGGLE_ROOT, *, expect_gpus: Optional[int] = 2, hours: Optional[float] = None, safety_minutes: Optional[float] = None,
                      cfg: Any = None, environ: Optional[Mapping[str, str]] = None, gpu_smoke: bool = True, network: bool = False) -> PreflightReport:
    """The notebook-level checks plus the GPU / RAM checks of ``preflight``.  ``expect_gpus=None`` skips the GPU count requirement (CPU smoke runs)."""
    env = detect(root, environ)
    checks: List[Check] = [Check("kaggle_env", OK if env.on_kaggle else WARN,
                                 f"Kaggle notebook ({env.run_type or 'run type unknown'}), root {env.root}" if env.on_kaggle else
                                 f"not a Kaggle notebook (no {env.working}, no $KAGGLE_KERNEL_RUN_TYPE): the paths and limits below describe this machine", False,
                                 {"root": str(env.root), "run_type": env.run_type})]
    checks += [check_working(env), check_inputs(env), check_previous_state(env), check_session_budget(hours, safety_minutes, cfg, environ)]
    checks += check_gpus(expect_gpus, smoke=gpu_smoke)
    checks.append(check_ram())
    checks.append(check_hf_token(env, environ))
    if network:
        checks.append(check_network())
    return PreflightReport(checks, {"root": str(env.root), "on_kaggle": env.on_kaggle, "python": sys.version.split()[0]})


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Kaggle notebook environment check (exit 0 = no required check failed, 2 = blocked)")
    ap.add_argument("--root", default=KAGGLE_ROOT, help="the Kaggle root (default /kaggle)")
    ap.add_argument("--expect-gpus", type=int, default=2, help="required GPU count (0 = CPU only, no requirement)")
    ap.add_argument("--hours", type=float, default=None, help="session budget in hours (default $RHAN_SESSION_HOURS, else 5)")
    ap.add_argument("--safety-minutes", type=float, default=None)
    ap.add_argument("--no-gpu-smoke", action="store_true")
    ap.add_argument("--network", action="store_true", help="also test a connection to huggingface.co")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    rep = check_environment(a.root, expect_gpus=a.expect_gpus or None, hours=a.hours, safety_minutes=a.safety_minutes, gpu_smoke=not a.no_gpu_smoke, network=a.network)
    print(json.dumps(rep.to_dict(), indent=1, default=str) if a.json else rep.render())
    return 0 if rep.ok else 2


if __name__ == "__main__":
    sys.exit(main())
