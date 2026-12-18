"""Shared test setup.

``smoke_run`` is ONE complete S0-S9 run of ``configs/integrated/smoke_cpu.yaml`` (a synthetic fixture, CPU, two to three minutes), built once per test session
and shared READ-ONLY by every test that needs a finished pipeline.  Developers may point ``RHAN_TEST_SMOKE_RUN`` at a directory to keep that run between pytest
invocations (it is built there on first use and verified-and-skipped afterwards; a change to the CONFIG is refused, a change to the CODE is not detected: delete
the directory after editing stage code).  A test that changes anything (edits a file, writes gate reports, takes a vault look,
interrupts a stage) must use ``smoke_copy`` - a private copy of that run - and never the shared directory.  Tests that are only about one module keep
using the small fixtures in ``fixtures.py``.
"""
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List

import pytest

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(ROOT))

SMOKE_CONFIG = ROOT / "configs" / "integrated" / "smoke_cpu.yaml"


@dataclass
class SmokeRun:
    dir: Path
    cfg: Any                      # RunConfig
    results: List[Any]            # StageResult per stage, in order

    def copy_to(self, dest: Path) -> "SmokeRun":
        shutil.copytree(self.dir, dest, symlinks=False)
        return SmokeRun(dest, self.cfg, self.results)


@pytest.fixture(scope="session")
def smoke_run(tmp_path_factory) -> SmokeRun:
    """A finished S0-S9 smoke run.  Treat as read-only (see the module docstring)."""
    from rhan.orchestration.configs import RunConfig
    from rhan.orchestration.context import StageStatus
    from rhan.orchestration.runner import PipelineRunner
    keep = os.environ.get("RHAN_TEST_SMOKE_RUN")
    run_dir = Path(keep) if keep else tmp_path_factory.mktemp("smoke_run") / "run"
    cfg = RunConfig.from_file(SMOKE_CONFIG)
    results = PipelineRunner(run_dir, cfg).run_all()
    bad = [(r.stage_id, r.status.value, r.message) for r in results if r.status != StageStatus.DONE]
    assert not bad, f"the shared smoke run did not finish: {bad}"
    return SmokeRun(run_dir, cfg, results)


# The same pipeline with the GLOBAL head (S1) as the evidence source instead of the object head (S2): S3/S4 read S1 logits, the world model (S5) is trained
# on the frozen global features (S0) and S7 replays S1 features.  It exercises the other branch of every "which head?" decision in the inference API.
S1_HEAD_OVERRIDES = {"S3": {"logits_from": "S1"}, "S4": {"logits_from": "S1"}, "S5": {"feature_from": "S0"}, "S7": {"feature_from": "S1"}}


@pytest.fixture(scope="session")
def s1_run(tmp_path_factory) -> SmokeRun:
    """A finished S0-S9 run whose evidence comes from the global S1 head.  Read-only, like ``smoke_run`` (``RHAN_TEST_S1_RUN`` keeps it between invocations)."""
    import dataclasses
    from rhan.orchestration.configs import RunConfig
    from rhan.orchestration.context import StageStatus
    from rhan.orchestration.runner import PipelineRunner
    keep = os.environ.get("RHAN_TEST_S1_RUN")
    run_dir = Path(keep) if keep else tmp_path_factory.mktemp("s1_run") / "run"
    base = RunConfig.from_file(SMOKE_CONFIG)
    stages = {k: dict(v) for k, v in base.stages.items()}
    for sid, over in S1_HEAD_OVERRIDES.items():
        stages.setdefault(sid, {}).update(over)
    cfg = dataclasses.replace(base, name="rhan-smoke-s1head", stages=stages)
    results = PipelineRunner(run_dir, cfg).run_all()
    bad = [(r.stage_id, r.status.value, r.message) for r in results if r.status != StageStatus.DONE]
    assert not bad, f"the S1-head smoke run did not finish: {bad}"
    return SmokeRun(run_dir, cfg, results)


@pytest.fixture
def smoke_copy(smoke_run, tmp_path) -> SmokeRun:
    """A private, writable copy of the shared smoke run."""
    return smoke_run.copy_to(tmp_path / "run_copy")
