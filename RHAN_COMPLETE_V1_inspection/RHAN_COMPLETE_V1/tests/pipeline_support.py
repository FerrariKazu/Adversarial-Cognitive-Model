"""Helpers shared by the pipeline-level tests (stages, CLI, evaluate, export)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

from rhan.ledger.events import EventLog
from rhan.orchestration.context import STAGE_ORDER, RunLayout
from rhan.training.session import SessionManager


@dataclass
class StopAfter(SessionManager):
    """A session that asks for a stop after ``n`` polls: a pause in the MIDDLE of the work, independent of the wall clock.

    The trainer polls once per optimizer step and the extractor once per shard, so ``n`` is a step/shard count."""
    n: int = 3
    polls: int = 0

    def should_stop(self) -> bool:
        self.polls += 1
        if self.polls > self.n:
            self.request_stop(f"test: stop requested after {self.n} polls")
        return super().should_stop()


def truncate_from(run_dir: Path, stage_id: str) -> RunLayout:
    """Delete ``stage_id`` and every later stage (and the gate reports): the state of a run just before that stage is run."""
    layout = RunLayout(run_dir)
    for sid in STAGE_ORDER[STAGE_ORDER.index(stage_id):]:
        shutil.rmtree(layout.stage_dir(sid), ignore_errors=True)
    for extra in ("gates", "evaluation", "vault", "export"):
        shutil.rmtree(Path(run_dir) / extra, ignore_errors=True)
    return layout


def manifests(run_dir: Path) -> Dict[str, Dict[str, Any]]:
    layout = RunLayout(run_dir)
    return {sid: layout.load_manifest(sid) for sid in STAGE_ORDER if layout.load_manifest(sid) is not None}


_VALIDATION_WORDS = re.compile(r"(?<!un)validated|(?<!un)calibrated|state[- ]of[- ]the[- ]art|proves?n?\b", re.IGNORECASE)


def overclaims(text: str) -> list:
    """Words a smoke/development statement must never use about itself (``UNVALIDATED`` and ``uncalibrated`` are fine)."""
    return _VALIDATION_WORDS.findall(text)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


G10_METRICS = ("paired_nll_vs_best_conventional_baseline", "selective_risk_at_target_coverage")


def g10_spec_file(tmp_path: Path, threshold: float = 1e6, name: str = "g10.json") -> Path:
    """A FROZEN G10 spec with lenient thresholds: enough to pass the freeze checks, worthless as evidence (and labelled so)."""
    p = tmp_path / name
    p.write_text(json.dumps({"G10": {"thresholds": {m: threshold for m in G10_METRICS}, "min_clusters": 2, "derivation": "preregistered:test-mechanics"}}))
    return p


def evaluated_ids(eval_dir: Path) -> set:
    """Every sequence key the evaluation replayed (one record per sequence and arm in ``system_eval.json``)."""
    episodes = json.loads((Path(eval_dir) / "system_eval.json").read_text())["episodes"]
    return {arm["key"] for ep in episodes for arm in ep.values() if isinstance(arm, dict) and "key" in arm}


def vault_events(run_dir: Path):
    log = EventLog(Path(run_dir) / "vault" / "ledger.jsonl", log_id="vault")
    return [e["event"] for e in log.events()], log


def tree_digest(root: Path) -> str:
    """One digest of every file (path and bytes) and directory under ``root``: equal before and after means nothing was written, changed or removed."""
    h = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            p = Path(dirpath) / name
            h.update(str(p.relative_to(root)).encode() + b"\0" + p.read_bytes() + b"\1")
        for name in dirnames:
            h.update(b"d:" + str((Path(dirpath) / name).relative_to(root)).encode() + b"\0")
    return h.hexdigest()
