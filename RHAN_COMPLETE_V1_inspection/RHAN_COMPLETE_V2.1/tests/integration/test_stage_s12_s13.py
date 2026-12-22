"""S12 (looped world model) and S13 (encoder bench) wired as extension stages, run through the real PipelineRunner on the smoke fixture.

Synthetic data: the numbers mean nothing about real parts; wiring, scope, invariants and identity are what is tested.
"""
import json

import pytest

from conftest import SMOKE_CONFIG
from rhan.orchestration.configs import EXT_STAGE_CONFIGS, RunConfig
from rhan.orchestration.context import RunLayout, StageStatus
from rhan.orchestration.registry import STAGES
from rhan.orchestration.runner import PipelineRunner


def test_registry_and_configs_know_s12_s13_without_changing_core():
    assert {"S12", "S13"} <= set(STAGES) and {"S12", "S13"} <= set(EXT_STAGE_CONFIGS)
    assert STAGES["S12"].gates == () and STAGES["S13"].gates == ()            # report-only: no gate is fed by these stages
    cfg = RunConfig.from_file(SMOKE_CONFIG)
    assert STAGES["S12"].requires(cfg.stage_config("S12")) == ("S0", "S2")
    assert STAGES["S13"].requires(cfg.stage_config("S13")) == ("S0",)
    assert RunConfig().identity_hash() == "11b15c29bc4016d4"                 # default run identity unchanged
    assert "S12" not in cfg.identity_dict()["stages"] and "S13" not in cfg.identity_dict()["stages"]


@pytest.fixture(scope="module")
def ext_run(tmp_path_factory):
    run_dir = tmp_path_factory.mktemp("s12s13") / "run"
    cfg = RunConfig.from_file(SMOKE_CONFIG)
    runner = PipelineRunner(run_dir, cfg)
    res = runner.run_all(upto="S2")
    assert all(r.status == StageStatus.DONE for r in res), [(r.stage_id, r.status, r.message) for r in res]
    r12 = runner.run_stages(["S12"])[0]
    r13 = runner.run_stages(["S13"])[0]
    return run_dir, cfg, r12, r13


def test_s12_runs_reports_exits_and_keeps_invariants(ext_run):
    run_dir, _, r12, _ = ext_run
    assert r12.status == StageStatus.DONE, r12.message
    m = RunLayout(run_dir).load_manifest("S12")
    assert m["scope"] == "smoke"
    assert m["invariants"] and all(m["invariants"].values()), m["invariants"]
    assert any(k.startswith("exit_0_") for k in m["metrics"])
    text = json.dumps([m["claims"], m["notes"]]).lower()
    assert "validated" not in text.replace("unvalidated", "")


def test_s13_runs_or_records_blocked_encoders_and_never_changes_defaults(ext_run):
    run_dir, _, _, r13 = ext_run
    assert r13.status in (StageStatus.DONE, StageStatus.BLOCKED), r13.message
    m = RunLayout(run_dir).load_manifest("S13")
    assert m["scope"] == "smoke"
    if r13.status == StageStatus.BLOCKED:                                     # the synthetic smoke fixture has no image route: S13 needs real image items
        assert "image" in r13.message.lower()
    else:
        assert m["invariants"] and all(m["invariants"].values()), m["invariants"]


def test_extension_stages_leave_core_gates_and_run_all_alone(ext_run):
    run_dir, _, _, _ = ext_run
    layout = RunLayout(run_dir)
    for sid in ("S3", "S4", "S5", "S6", "S7", "S8", "S9"):
        assert layout.status(sid) == StageStatus.PENDING                      # S12/S13 never trigger or replace a core stage
