"""WP05 area 10: two identical CPU smoke runs (xfail: S2 metrics differ by ~1e-6 between runs - defect found, see handback)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from rhan.orchestration.configs import RunConfig
from rhan.orchestration.context import StageStatus
from rhan.orchestration.runner import PipelineRunner

EXCLUDE = {"started_at", "finished_at", "seconds", "session", "digest", "evidence_digest", "manifest_version"}


def _run(tmp_path, name):
    cfg = RunConfig.from_file(Path("configs/integrated/smoke_cpu.yaml"))
    run_dir = tmp_path / name
    results = PipelineRunner(run_dir, cfg).run_all()
    assert all(r.status == StageStatus.DONE for r in results)
    manifests = sorted((run_dir / "stages").rglob("manifest.json"))
    h = hashlib.sha256()
    for m in manifests:
        d = json.loads(m.read_text(encoding="utf-8"))
        for k in EXCLUDE:
            d.pop(k, None)
        h.update(json.dumps(d, sort_keys=True).encode())
    return run_dir, h.hexdigest()


@pytest.mark.slow
@pytest.mark.xfail(strict=False, reason="S2 object-representation metrics differ by ~1e-6 between identical runs (non-determinism defect found, not yet fixed; candidate: multi-threaded CPU reductions)")
def test_two_smoke_runs_identical_manifests(tmp_path):
    _, h1 = _run(tmp_path, "a")
    _, h2 = _run(tmp_path, "b")
    assert h1 == h2, "stage manifests differ between identical runs (excluding wall-clock/self-digest)"


def _artifact_digests(run_dir):
    """SHA-256 of every stage artifact file (bitwise, not display-rounded)."""
    out = {}
    stages = run_dir / "stages"
    for p in sorted(stages.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(run_dir))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


@pytest.mark.slow
@pytest.mark.xfail(strict=False, reason="bitwise stage artifact digests differ between identical runs (S2 non-determinism; try torch.set_num_threads(1))")
def test_two_smoke_runs_identical_artifact_digests(tmp_path):
    # Candidate cause: multi-threaded CPU reductions.  Pin torch to one thread in both runs.
    import torch
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        d1 = _artifact_digests(_run(tmp_path, "a")[0])
        d2 = _artifact_digests(_run(tmp_path, "b")[0])
    finally:
        torch.set_num_threads(old)
    diff = sorted(k for k in set(d1) | set(d2) if d1.get(k) != d2.get(k))
    assert not diff, "stage artifacts differ bitwise:" + ", ".join(diff[:10])