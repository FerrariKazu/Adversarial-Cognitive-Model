"""WP05 area 6: blocking the network must not break the core CPU pipeline."""
from __future__ import annotations

from pathlib import Path

import pytest

from rhan.orchestration.configs import RunConfig
from rhan.orchestration.context import StageStatus
from rhan.orchestration.runner import PipelineRunner


@pytest.mark.slow
def test_cpu_pipeline_completes_with_socket_blocked(tmp_path, monkeypatch):
    def refuse(*a, **k):
        raise OSError("network blocked")

    monkeypatch.setattr("rhan.orchestration.preflight.socket.create_connection", refuse)

    cfg = RunConfig.from_file(Path("configs/integrated/smoke_cpu.yaml"))
    run_dir = tmp_path / "run"
    results = PipelineRunner(run_dir, cfg).run_all()
    bad = [(r.stage_id, r.status.value, r.message) for r in results if r.status != StageStatus.DONE]
    assert not bad, f"pipeline did not finish with network blocked: {bad}"