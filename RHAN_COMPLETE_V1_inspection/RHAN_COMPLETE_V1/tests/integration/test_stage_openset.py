"""S10 on the smoke fixture (synthetic data: the numbers mean nothing about real parts; the mechanics and the invariants are what is tested)."""
import json
import pytest

from conftest import SMOKE_CONFIG
from rhan.orchestration.configs import RunConfig
from rhan.orchestration.context import StageStatus, RunLayout
from rhan.orchestration.runner import PipelineRunner


@pytest.fixture(scope="module")
def s10_run(tmp_path_factory):
    run_dir = tmp_path_factory.mktemp("s10") / "run"
    cfg = RunConfig.from_file(SMOKE_CONFIG)
    runner = PipelineRunner(run_dir, cfg)
    res = runner.run_all(upto="S3")
    assert all(r.status == StageStatus.DONE for r in res), [(r.stage_id, r.status, r.message) for r in res]
    r10 = runner.run_stages(["S10"])[0]
    return run_dir, cfg, r10


def test_s10_runs_and_reports_arms(s10_run):
    run_dir, cfg, r10 = s10_run
    assert r10.status == StageStatus.DONE, r10.message
    m = RunLayout(run_dir).load_manifest("S10")
    arms = m["metrics"]["arms"]
    assert set(arms) == {"v1", "maha", "knn", "max_logit", "energy", "combined"}
    for a in arms.values():
        for k in ("ood_accept_rate", "id_coverage", "id_accepted_risk"):
            assert {"estimate", "lo", "hi"} <= set(a[k])
    assert set(m["metrics"]["gates"]["G11"]) == {"ood_accept_rate_combined", "ood_accept_reduction_vs_v1", "id_coverage_loss_vs_v1", "id_accepted_risk_combined"}
    assert m["scope"] == "smoke"


def test_s10_invariants_all_true_and_no_overclaim(s10_run):
    run_dir, _, _ = s10_run
    m = RunLayout(run_dir).load_manifest("S10")
    assert m["invariants"] and all(m["invariants"].values()), m["invariants"]
    text = json.dumps([m["claims"], m["notes"]]).lower()
    assert "validated" not in text.replace("unvalidated", "")


def test_core_run_identity_unchanged_by_extension_stage(s10_run):
    _, cfg, _ = s10_run
    assert "S10" not in cfg.identity_dict()["stages"]            # a V1 run configuration keeps its identity under V2 code


def test_s10_blocks_without_novel_categories(tmp_path):
    from rhan.orchestration.cli import apply_overrides
    base = RunConfig.from_file(SMOKE_CONFIG).to_dict()
    cfg = RunConfig.from_dict(apply_overrides(base, ["data.ood_synthetic_classes=0"]))
    runner = PipelineRunner(tmp_path / "run", cfg)
    assert all(r.status == StageStatus.DONE for r in runner.run_all(upto="S3"))
    r = runner.run_stages(["S10"])[0]
    assert r.status == StageStatus.BLOCKED and "novel" in r.message


def test_g11_addendum_freezes_only_before_s10_has_run(tmp_path, s10_run):
    """The extension gate's thresholds can be pre-registered into a run whose main freeze exists, until S10 starts; the original freeze is not touched."""
    from pathlib import Path
    from rhan.core.errors import ConfigError
    from rhan.orchestration.prereg import freeze, freeze_addendum
    root = Path(__file__).resolve().parents[2] / "configs" / "prereg"
    runner = PipelineRunner(tmp_path / "run", RunConfig.from_file(SMOKE_CONFIG))
    runner.run_all(upto="S0")
    with pytest.raises(ConfigError, match="main thresholds"):
        freeze_addendum(tmp_path / "run", root / "gate_thresholds_v3_ext.json", "v2ext", ("S10",))
    freeze(tmp_path / "run", root / "gate_thresholds_v2.json", "tester", False)
    before = (tmp_path / "run" / "prereg" / "frozen_specs.json").read_bytes()
    rec = freeze_addendum(tmp_path / "run", root / "gate_thresholds_v3_ext.json", "v2ext", ("S10",))
    assert rec["pre_registered"] and rec["gates_frozen"] == ["G11"] and (tmp_path / "run" / "prereg" / "frozen_specs.json").read_bytes() == before
    assert freeze_addendum(tmp_path / "run", root / "gate_thresholds_v3_ext.json", "v2ext", ("S10",))["sha256"] == rec["sha256"], "idempotent for the same file"
    other = tmp_path / "other.json"
    obj = json.loads((root / "gate_thresholds_v3_ext.json").read_text())
    obj["G11"]["thresholds"]["ood_accept_rate_combined"] = 0.99
    other.write_text(json.dumps(obj))
    with pytest.raises(ConfigError, match="different file"):
        freeze_addendum(tmp_path / "run", other, "v2ext", ("S10",))
    run_dir, _, _ = s10_run                                           # a run where S10 already ran: too late
    freeze(run_dir, root / "gate_thresholds_v2.json", "tester", True)
    with pytest.raises(ConfigError, match="already run"):
        freeze_addendum(run_dir, root / "gate_thresholds_v3_ext.json", "v2ext", ("S10",))
