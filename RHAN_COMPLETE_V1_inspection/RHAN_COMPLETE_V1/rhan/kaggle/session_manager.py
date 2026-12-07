"""One Kaggle session of a run: a wall-clock budget, a clean stop, a record, a hand-over.

``SessionManager`` (``rhan.training``) already makes a stage stop at a step boundary with a fresh checkpoint when its budget runs out or a signal arrives;
``PipelineRunner`` already skips what is DONE and resumes what is PAUSED.  This module adds what is specific to hopping between sessions:

* the budget comes from one place with a clear precedence (explicit argument > ``RHAN_SESSION_HOURS`` > the run config's ``max_session_seconds`` > 5 h), and a
  budget that leaves no room for the safety margin is an error, not a silent zero-length session;
* every session appends to ``<run>/sessions.jsonl`` (begin / end, budget, why it stopped, exit code, stage table): a run that took four sessions says so;
* a session that ends PAUSED or DONE ends by *sealing* the run (``checkpoint_manager.seal``), so the next session can restore it from the saved output.

Kaggle's own limits (per-session wall clock, weekly GPU quota) are not readable from inside a notebook: the budget is what YOU set, and it should sit below
your actual limit by at least the safety margin (default 20 min, which has to cover the last checkpoint, the manifests and the seal).
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..core.errors import ConfigError
from ..core.hashing import atomic_write_text
from ..training.session import EXIT_DONE, EXIT_FAILED, EXIT_PAUSED, SessionManager

ENV_HOURS = "RHAN_SESSION_HOURS"
DEFAULT_HOURS = 5.0
DEFAULT_SAFETY_MINUTES = 20.0
SESSIONS_FILE = "sessions.jsonl"


# ---------------------------------------------------------------------------------------------------------------------- budget
def resolve_budget(hours: Optional[float] = None, safety_minutes: Optional[float] = None, cfg: Any = None,
                   environ: Optional[Mapping[str, str]] = None) -> Tuple[float, float]:
    """-> (max_seconds, safety_seconds).  Precedence: ``hours`` > ``$RHAN_SESSION_HOURS`` > ``cfg.max_session_seconds`` > 5 h."""
    env = os.environ if environ is None else environ
    src = "default"
    if hours is not None:
        h, src = hours, "argument"
    elif env.get(ENV_HOURS):
        try:
            h, src = float(env[ENV_HOURS]), f"${ENV_HOURS}"
        except ValueError as e:
            raise ConfigError(f"${ENV_HOURS}={env[ENV_HOURS]!r} is not a number of hours") from e
    elif cfg is not None and getattr(cfg, "max_session_seconds", None):
        h, src = float(cfg.max_session_seconds) / 3600.0, "run config max_session_seconds"
    else:
        h = DEFAULT_HOURS
    if safety_minutes is not None:
        safety = float(safety_minutes) * 60.0
    elif cfg is not None and getattr(cfg, "session_safety_s", None) is not None:
        safety = float(cfg.session_safety_s)
    else:
        safety = DEFAULT_SAFETY_MINUTES * 60.0
    if not (math.isfinite(h) and h > 0):
        raise ConfigError(f"the session budget must be a positive number of hours (got {h!r} from {src})")
    if not (math.isfinite(safety) and safety >= 0):
        raise ConfigError(f"the safety margin must be >= 0 (got {safety!r} s)")
    if safety >= h * 3600.0:
        raise ConfigError(f"the safety margin ({safety / 60:.0f} min) leaves no working time in a {h:g} h session (from {src}): raise the budget or lower the margin")
    return h * 3600.0, safety


# ---------------------------------------------------------------------------------------------------------------------- the session record
def _append(path: Path, rec: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_sessions(run_dir: str | Path) -> List[Dict[str, Any]]:
    """The records of ``sessions.jsonl`` in order.  A torn last line (a session killed mid-write) is ignored; a torn line elsewhere raises, since it means the
    file was edited."""
    p = Path(run_dir) / SESSIONS_FILE
    if not p.exists():
        return []
    lines = p.read_text(encoding="utf-8").splitlines()
    out: List[Dict[str, Any]] = []
    for i, ln in enumerate(lines):
        if not ln.strip():
            continue
        try:
            out.append(json.loads(ln))
        except ValueError as e:
            if i == len(lines) - 1:
                break
            raise ConfigError(f"{p}: line {i + 1} is not valid JSON ({e}): the session record was edited") from e
    return out


def n_sessions(run_dir: str | Path) -> int:
    return sum(1 for r in read_sessions(run_dir) if r.get("event") == "begin")


class KaggleSession:
    """``with KaggleSession(run_dir, hours=5) as ks: PipelineRunner(run_dir, cfg, session=ks.manager).run_all()``.

    On entry it installs the SIGTERM/SIGINT handlers and writes the ``begin`` record; on exit it restores the handlers and writes the ``end`` record (with the
    exit code given to ``finish``, or 130 for a KeyboardInterrupt and 1 for any other exception).  It never swallows an exception."""

    def __init__(self, run_dir: str | Path, *, hours: Optional[float] = None, safety_minutes: Optional[float] = None, cfg: Any = None,
                 environ: Optional[Mapping[str, str]] = None, clock: Callable[[], float] = time.monotonic, now: Callable[[], float] = time.time,
                 install_signals: bool = True):
        self.run_dir = Path(run_dir)
        self.max_seconds, self.safety_seconds = resolve_budget(hours, safety_minutes, cfg, environ)
        self.manager = SessionManager(max_seconds=self.max_seconds, safety_margin_s=self.safety_seconds, clock=clock)
        self._now, self._install = now, install_signals
        self.index = 0
        self.exit_code: Optional[int] = None
        self.note = ""
        self._closed = False

    @property
    def path(self) -> Path:
        return self.run_dir / SESSIONS_FILE

    def __enter__(self) -> "KaggleSession":
        self.index = n_sessions(self.run_dir) + 1
        if self._install:
            self.manager.install_signal_handlers()
        _append(self.path, {"event": "begin", "session": self.index, "at": self._now(), "budget_s": self.max_seconds, "safety_s": self.safety_seconds,
                            "pid": os.getpid()})
        return self

    def finish(self, exit_code: int, note: str = "") -> None:
        self.exit_code, self.note = int(exit_code), note

    def __exit__(self, et, ev, tb) -> bool:
        if et is None:
            code = EXIT_DONE if self.exit_code is None else self.exit_code
        elif issubclass(et, KeyboardInterrupt):
            code = 130
        else:
            code = EXIT_FAILED
        reason = self.manager.reason or ("" if et is None else f"{et.__name__}: {ev}")
        try:
            _append(self.path, {"event": "end", "session": self.index, "at": self._now(), "elapsed_s": round(self.manager.elapsed, 3), "exit_code": code,
                                "reason": reason, "note": self.note})
        finally:
            self._closed = True
            if self._install:
                self.manager.restore_signal_handlers()
        return False


# ---------------------------------------------------------------------------------------------------------------------- what to do next
def next_action(run_dir: str | Path) -> Dict[str, Any]:
    """Read-only: what the next session should do.  -> {"action": "start" | "resume" | "done" | "inspect" | "blocked", "detail", "stages"}"""
    from ..orchestration.context import STAGE_ORDER, RunLayout, StageStatus
    lay = RunLayout(run_dir)
    if not (Path(run_dir) / "stages").exists():
        return {"action": "start", "detail": "no run here yet: `train` starts one", "stages": {}}
    st = {s: lay.status(s) for s in STAGE_ORDER}
    names = {s: v.value for s, v in st.items()}
    bad = [s for s, v in st.items() if v == StageStatus.FAILED]
    if bad:
        return {"action": "inspect", "detail": f"stage(s) {bad} FAILED: read stages/<name>/log.jsonl and the manifest before resuming", "stages": names}
    blocked = [s for s, v in st.items() if v == StageStatus.BLOCKED]
    todo = [s for s, v in st.items() if v in (StageStatus.PENDING, StageStatus.RUNNING, StageStatus.PAUSED, StageStatus.STALE)]
    if todo:
        return {"action": "resume", "detail": f"{len(todo)} stage(s) left ({', '.join(todo)}): `resume` continues from the last checkpoint", "stages": names}
    if blocked:
        return {"action": "blocked", "detail": f"every stage that can run is DONE; BLOCKED by design: {blocked} (see their manifests)", "stages": names}
    return {"action": "done", "detail": "every stage is DONE: `validate`, `evaluate`, `export` come next", "stages": names}


# ---------------------------------------------------------------------------------------------------------------------- one whole session
@dataclass
class SessionOutcome:
    exit_code: int
    results: List[Any]
    action: Dict[str, Any]
    seal: Optional[Any] = None
    seal_error: str = ""
    session: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {"exit_code": self.exit_code, "session": self.session, "action": self.action, "seal": None if self.seal is None else self.seal.to_dict(),
                "seal_error": self.seal_error, "stages": [{"stage": r.stage_id, "status": r.status.value, "message": r.message[:120]} for r in self.results]}


def run_session(run_dir: str | Path, cfg: Any, *, stages: Optional[Sequence[str]] = None, upto: Optional[str] = None, force: bool = False,
                hours: Optional[float] = None, safety_minutes: Optional[float] = None, base: Optional[str | Path] = None, cache_dir: Optional[str | Path] = None,
                seal_cap_gib: Optional[float] = None, store: Any = None, environ: Optional[Mapping[str, str]] = None, verbose: bool = False,
                install_signals: bool = True, runner_cls: Any = None) -> SessionOutcome:
    """Run the stages that remain, stop cleanly at the budget, and (when ``base`` is given) seal the run for the next session.

    Equivalent to ``cli train|resume`` plus the session record and the seal.  A seal that fails (the output is over its size cap) does not turn a PAUSED
    or DONE run into a failure: the exit code is the pipeline's, and ``seal_error`` says what to do."""
    from ..orchestration.cli import _results_code                                   # one mapping of stage results to exit codes, shared with the CLI
    from ..orchestration.runner import PipelineRunner
    from .checkpoint_manager import DEFAULT_CAP_GIB, seal as seal_run

    run_dir = Path(run_dir)
    runner_cls = runner_cls or PipelineRunner
    with KaggleSession(run_dir, hours=hours, safety_minutes=safety_minutes, cfg=cfg, environ=environ, install_signals=install_signals) as ks:
        runner = runner_cls(run_dir, cfg, store=store, verbose=verbose, session=ks.manager)
        ids = list(stages) if stages else None
        results = runner.run_stages(ids, force=force) if ids else runner.run_all(upto=upto, force=force)
        code = _results_code(results)
        ks.finish(code, note=("paused: " + ks.manager.reason) if code == EXIT_PAUSED and ks.manager.reason else "")
    # the seal comes AFTER the session record is closed: the state file hashes ``sessions.jsonl`` as it will be handed over, and nothing may append to it afterwards
    seal_report, seal_error = None, ""
    if base is not None and code in (EXIT_DONE, EXIT_PAUSED):
        try:
            seal_report = seal_run(base, run_dir, cache_dir, cap_gib=DEFAULT_CAP_GIB if seal_cap_gib is None else seal_cap_gib, session_index=ks.index)
        except Exception as e:  # noqa: BLE001  a failed seal must not hide the pipeline's own result
            seal_error = f"{type(e).__name__}: {e}"
            _append(ks.path, {"event": "seal_failed", "session": ks.index, "at": time.time(), "error": seal_error})        # no state file exists to be invalidated by this
    return SessionOutcome(code, list(results), next_action(run_dir), seal_report, seal_error, ks.index)


def write_session_summary(run_dir: str | Path, out: Optional[str | Path] = None) -> Path:
    """A human-readable account of every session of a run (``sessions.md`` next to the records)."""
    recs = read_sessions(run_dir)
    ends = {r["session"]: r for r in recs if r.get("event") == "end"}
    lines = ["# Sessions", "", "| session | budget (h) | elapsed (h) | exit | why it stopped |", "|---|---|---|---|---|"]
    for r in recs:
        if r.get("event") != "begin":
            continue
        e = ends.get(r["session"])
        lines.append(f"| {r['session']} | {r['budget_s'] / 3600:.2f} | " + (f"{e['elapsed_s'] / 3600:.2f} | {e['exit_code']} | {e.get('reason') or e.get('note') or ''}" if e
                                                                           else "- | - | no end record (killed hard, or still running)"))
    p = Path(out) if out else Path(run_dir) / "sessions.md"
    atomic_write_text(p, "\n".join(lines) + "\n")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``run`` one session (the notebooks' equivalent of ``train`` / ``resume`` + record + seal), ``next`` (what to do), ``summary`` (sessions.md)."""
    import argparse
    import sys
    ap = argparse.ArgumentParser(description="One Kaggle session of a RHAN run: exit 0 done, 75 paused (restore + resume next session), 1 failed, 2 blocked")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the stages that remain until done or until the session budget is used")
    r.add_argument("--config", required=True)
    r.add_argument("--run-dir", required=True)
    r.add_argument("--hours", type=float, default=None, help="session budget (default $RHAN_SESSION_HOURS, else the config's max_session_seconds, else 5)")
    r.add_argument("--safety-minutes", type=float, default=None)
    r.add_argument("--stages", default=None, help="comma-separated stage ids (default: all)")
    r.add_argument("--upto", default=None)
    r.add_argument("--base", default=None, help="the directory saved as the notebook output (/kaggle/working): the run is sealed there at the end")
    r.add_argument("--set", action="append", default=[], help="config override key=value (repeatable)")
    n = sub.add_parser("next", help="what the next session should do")
    n.add_argument("--run-dir", required=True)
    s = sub.add_parser("summary", help="write sessions.md")
    s.add_argument("--run-dir", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "next":
        print(json.dumps(next_action(a.run_dir), indent=1))
        return 0
    if a.cmd == "summary":
        print(write_session_summary(a.run_dir))
        return 0
    from ..orchestration.cli import apply_overrides
    from ..orchestration.configs import RunConfig
    cfg = RunConfig.from_dict(apply_overrides(RunConfig.from_file(a.config).to_dict(), list(a.set)))
    out = run_session(a.run_dir, cfg, stages=[x.strip() for x in a.stages.split(",")] if a.stages else None, upto=a.upto, hours=a.hours,
                      safety_minutes=a.safety_minutes, base=a.base, cache_dir=cfg.data_config().cache_root or None)
    print(json.dumps(out.to_dict(), indent=1, default=str))
    print(f"\nsession {out.session}: {out.action['action'].upper()}: {out.action['detail']}", file=sys.stderr)
    return out.exit_code
