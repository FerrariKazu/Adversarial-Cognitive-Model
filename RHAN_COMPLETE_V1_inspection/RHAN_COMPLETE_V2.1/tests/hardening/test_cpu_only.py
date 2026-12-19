"""WP05 area 11: the smoke pipeline must run with CUDA_VISIBLE_DEVICES="".

Run in a subprocess so setting CUDA_VISIBLE_DEVICES in this process cannot poison
other tests (torch caches CUDA availability after the first query).  Marked slow.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.slow
def test_smoke_pipeline_runs_cpu_only(tmp_path):
    code = (
        "import sys; from pathlib import Path\n"
        "from rhan.orchestration.configs import RunConfig\n"
        "from rhan.orchestration.context import StageStatus\n"
        "from rhan.orchestration.runner import PipelineRunner\n"
        "cfg = RunConfig.from_file(Path('configs/integrated/smoke_cpu.yaml'))\n"
        "run_dir = Path(sys.argv[1])\n"
        "results = PipelineRunner(run_dir, cfg).run_all()\n"
        "bad = [(r.stage_id, r.status.value, r.message) for r in results if r.status != StageStatus.DONE]\n"
        "assert not bad, f'pipeline did not finish CPU-only: {bad}'\n"
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "run")],
        cwd=str(ROOT), capture_output=True, text=True, env=env, timeout=1800,
    )
    assert proc.returncode == 0, (proc.stdout[-2000:], proc.stderr[-2000:])
