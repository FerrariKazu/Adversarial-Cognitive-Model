"""``PipelineRunner``: runs stages with identity checks, resume, staleness detection and a verifiable record of every result.

Resume semantics
  * a stage whose manifest is DONE with an unchanged identity (config hash, seed, upstream digests) and intact outputs is skipped;
  * PAUSED / RUNNING (killed) / FAILED with an unchanged identity continue from the stage's own checkpoints;
  * a changed identity is refused unless ``force=True``, which archives the old stage directory first (never overwrites it);
  * a DONE stage whose upstream digest changed is STALE and is neither reported complete nor consumed.
"""
from __future__ import annotations

import shutil
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..core.errors import IntegrityError, ResumeError, StageBlocked
from ..core.log import JsonlLogger
from ..storage.base import ArtifactStore
from ..training.session import EXIT_DONE, EXIT_FAILED, EXIT_PAUSED, SessionManager
from .configs import RunConfig
from .context import (ALL_STAGE_NAMES, ALL_STAGE_ORDER, STAGE_NAMES, STAGE_ORDER, RunLayout, StageContext, StageOutcome, StageStatus, hash_outputs, to_jsonable, verify_outputs,
                      versions)
from .registry import STAGES

EXIT_BLOCKED = 2
_EXIT = {StageStatus.DONE: EXIT_DONE, StageStatus.PAUSED: EXIT_PAUSED, StageStatus.FAILED: EXIT_FAILED, StageStatus.BLOCKED: EXIT_BLOCKED}


@dataclass
class StageResult:
    stage_id: str
    status: StageStatus
    exit_code: int
    skipped: bool = False
    message: str = ""
    manifest: Optional[Dict[str, Any]] = None


class PipelineRunner:
    def __init__(self, run_dir: str | Path, cfg: RunConfig, store: Optional[ArtifactStore] = None, verbose: bool = False,
                 session: Optional[SessionManager] = None):
        self.layout = RunLayout(run_dir)
        self.cfg = cfg
        self.store = store
        self.verbose = verbose
        self.session = session or SessionManager(max_seconds=cfg.max_session_seconds, safety_margin_s=cfg.session_safety_s)
        self.layout.write_run(cfg.to_dict(), cfg.identity_hash(), cfg.seed, cfg.name)

    # ---------------------------------------------------------------------------------------------------- helpers
    def requires(self, stage_id: str) -> tuple:
        return tuple(STAGES[stage_id].requires(self.cfg.stage_config(stage_id)))

    def identity(self, stage_id: str) -> Dict[str, Any]:
        scfg = self.cfg.stage_config(stage_id)
        req = self.requires(stage_id)
        inputs = {up: self.layout.digest_of(up) for up in req}
        ident: Dict[str, Any] = {"stage_id": stage_id, "config_hash": scfg.identity_hash(), "seed": self.cfg.seed, "inputs": inputs}
        if stage_id != "S0" and "S0" in req:
            ident["data_hash"] = (self.layout.load_manifest("S0") or {}).get("data_hash", "")
        return ident

    def blocked_upstream(self, stage_id: str) -> List[str]:
        return [up for up in self.requires(stage_id) if self.layout.status(up) != StageStatus.DONE]

    def _archive(self, stage_id: str) -> Path:
        src = self.layout.stage_dir(stage_id)
        dst = self.layout.root / "stages" / "_superseded" / f"{ALL_STAGE_NAMES[stage_id]}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        return dst

    # ---------------------------------------------------------------------------------------------------- one stage
    def run_stage(self, stage_id: str, force: bool = False) -> StageResult:
        spec = STAGES[stage_id]
        bad = self.blocked_upstream(stage_id)
        if bad:
            raise StageBlocked(f"{stage_id} cannot run: upstream stage(s) not DONE: " + ", ".join(f"{b}={self.layout.status(b).value}" for b in bad))
        ident = self.identity(stage_id)
        old = self.layout.load_manifest(stage_id)
        if old is not None:
            keys = [k for k in ident if not (stage_id == "S0" and k == "data_hash")]
            same = all(old.get(k) == ident[k] for k in keys)
            if not same:
                if not force:
                    diff = [k for k in keys if old.get(k) != ident[k]]
                    raise ResumeError(f"{stage_id} was produced with a different identity ({', '.join(diff)} changed); refusing to mix results. "
                                      f"Use force=True/--force to archive the old stage directory and recompute.")
                self._archive(stage_id)
                old = None
            elif old["status"] == StageStatus.DONE.value:
                problems = verify_outputs(self.layout.stage_dir(stage_id), old.get("outputs", {}))
                if not self.layout.evidence_intact(stage_id):
                    problems.append("manifest.json: its metrics/invariants/claims were modified after it was written")
                if not problems:
                    return StageResult(stage_id, StageStatus.DONE, EXIT_DONE, True, "already DONE (identity and output hashes verified)", old)
                if not force:
                    raise IntegrityError(f"{stage_id} is marked DONE but its outputs changed on disk: {problems[:3]}; use force to recompute")
                self._archive(stage_id)
                old = None
        scfg = self.cfg.stage_config(stage_id)
        sdir = self.layout.stage_dir(stage_id)
        sdir.mkdir(parents=True, exist_ok=True)
        data_cfg = self.cfg.data_config()
        started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        resumed = old is not None
        self.layout.write_manifest(stage_id, {**ident, "status": StageStatus.RUNNING.value, "started_at": started, "scope": data_cfg.scope,
                                              "outputs": {}, "resumed": resumed})
        scfg.save(sdir / "stage_config.json")
        logger = JsonlLogger(sdir / "log.jsonl", echo=self.verbose, name=f"rhan.{stage_id}")
        ctx = StageContext(self.layout, stage_id, scfg, data_cfg, self.cfg.seed, data_cfg.scope, logger, self.session, self.store, self.cfg.name)
        logger.event("stage_start", stage=stage_id, resumed=resumed, identity=ident)
        t0 = time.time()
        try:
            outcome = spec.run(ctx)
        except StageBlocked as e:
            outcome = StageOutcome(StageStatus.BLOCKED, blocked_reason=str(e))
        except BaseException as e:  # noqa: BLE001 - record then re-raise: a failed stage must leave an honest manifest behind
            self.layout.write_manifest(stage_id, {**ident, "status": StageStatus.FAILED.value, "started_at": started, "scope": data_cfg.scope,
                                                  "outputs": {}, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-4000:]})
            logger.event("stage_failed", stage=stage_id, error=f"{type(e).__name__}: {e}")
            raise
        finished = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        outputs = hash_outputs(sdir) if outcome.status != StageStatus.PAUSED else {}
        if stage_id == "S0":
            ident = {**ident, "data_hash": outcome.data_hash}
        m = {**ident, "status": outcome.status.value, "started_at": started, "finished_at": finished, "seconds": round(time.time() - t0, 3),
             "scope": data_cfg.scope, "outputs": outputs, "metrics": to_jsonable(outcome.metrics), "notes": outcome.notes, "claims": outcome.claims,
             "invariants": outcome.invariants, "blocked_reason": outcome.blocked_reason, "resumed": resumed, "versions": versions(),
             "session": {"elapsed_s": round(self.session.elapsed, 1), "stop_reason": self.session.reason}}
        self.layout.write_manifest(stage_id, m)
        m = self.layout.load_manifest(stage_id) or m                    # what is on disk (JSON-normalised, with its digest), not a look-alike
        logger.event("stage_end", stage=stage_id, status=outcome.status.value, seconds=m["seconds"])
        return StageResult(stage_id, outcome.status, _EXIT[outcome.status], False, outcome.blocked_reason, m)

    # ---------------------------------------------------------------------------------------------------- many stages
    def run_stages(self, stage_ids: Sequence[str], force: bool = False, stop_on_pause: bool = True) -> List[StageResult]:
        out: List[StageResult] = []
        for i, sid in enumerate(stage_ids):
            bad = self.blocked_upstream(sid)
            if bad:
                out.append(StageResult(sid, self.layout.status(sid), EXIT_BLOCKED, True,
                                       "skipped: upstream not DONE (" + ", ".join(f"{b}={self.layout.status(b).value}" for b in bad) + ")"))
                continue
            r = self.run_stage(sid, force=force)
            out.append(r)
            if r.status == StageStatus.PAUSED and stop_on_pause:
                break
            if self.session.should_stop():
                # The session is out of time with work still to do.  Say so (exit 75, "resume me"): a loop that re-launches until exit 0 must not
                # mistake "the budget ended between two stages" for "the pipeline is complete".
                pending = next((s for s in stage_ids[i + 1:] if self.layout.status(s) != StageStatus.DONE), None)
                if pending is not None:
                    out.append(StageResult(pending, self.layout.status(pending), EXIT_PAUSED, True,
                                           f"not started: {self.session.reason or 'a stop was requested'}; `resume` continues from here"))
                break
        return out

    def run_all(self, upto: Optional[str] = None, force: bool = False) -> List[StageResult]:
        ids = [s for s in STAGE_ORDER if upto is None or STAGE_ORDER.index(s) <= STAGE_ORDER.index(upto)]
        return self.run_stages(ids, force=force)

    # ---------------------------------------------------------------------------------------------------- status / verification
    def status_table(self) -> List[Dict[str, Any]]:
        rows = []
        for sid in ALL_STAGE_ORDER:
            m = self.layout.load_manifest(sid)
            if sid not in STAGE_NAMES and m is None:
                continue                                              # extension stages are listed only once they have been run
            rows.append({"stage": sid, "title": STAGES[sid].title, "status": self.layout.status(sid).value,
                         "scope": None if m is None else m.get("scope"), "resumed": None if m is None else m.get("resumed"),
                         "reason": None if m is None else (m.get("blocked_reason") or m.get("error") or ""),
                         "gates": list(STAGES[sid].gates)})
        return rows

    def verify(self) -> Dict[str, Any]:
        """Recompute every output hash, re-check input digests and config hashes.  Pure read-only audit of the run directory."""
        issues: List[str] = []
        checked = 0
        for sid in ALL_STAGE_ORDER:
            m = self.layout.load_manifest(sid)
            if m is None:
                continue
            sdir = self.layout.stage_dir(sid)
            if m["status"] == StageStatus.DONE.value or m["status"] == StageStatus.BLOCKED.value:
                for p in verify_outputs(sdir, m.get("outputs", {})):
                    issues.append(f"{sid}: {p}")
                checked += len(m.get("outputs", {}))
            if not self.layout.evidence_intact(sid):
                issues.append(f"{sid}: manifest.json metrics/invariants/claims were modified after it was written (evidence digest mismatch)")
            if self.layout.status(sid) == StageStatus.STALE:
                issues.append(f"{sid}: STALE (an upstream stage changed after it ran)")
            cfg_file = sdir / "stage_config.json"
            if not cfg_file.exists():
                issues.append(f"{sid}: stage_config.json missing")
            else:
                scfg = self.cfg.stage_config(sid)
                import json
                stored = json.loads(cfg_file.read_text(encoding="utf-8"))
                if stored != json.loads(json.dumps(scfg.to_dict(), default=list)):
                    issues.append(f"{sid}: stage_config.json differs from the current run config (config edited after the stage ran)")
        return {"ok": not issues, "issues": issues, "files_checked": checked, "stages": self.layout.summary()}
