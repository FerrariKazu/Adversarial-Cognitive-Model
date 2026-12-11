import json
import shutil
from pathlib import Path

import pytest

from rhan.core.errors import ConfigError
from rhan.evaluation.collectors import load_specs
from rhan.orchestration.prereg import freeze
from rhan.orchestration.context import RunLayout

SPEC = Path(__file__).resolve().parents[2] / "configs" / "prereg" / "gate_thresholds_v1.json"


def test_shipped_threshold_file_freezes_every_gate_it_names(tmp_path):
    rec = freeze(tmp_path / "run", SPEC, who="pytest")
    assert rec["pre_registered"] and set(rec["gates_frozen"]) >= {"G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9", "G10"} and "G1" not in rec["gates_frozen"]
    specs = load_specs(tmp_path / "run" / "prereg" / "frozen_specs.json")
    assert specs["G7"].is_frozen and specs["G7"].derivation.startswith("preregistered:")


def test_second_freeze_is_idempotent_and_a_different_file_is_refused(tmp_path):
    a = freeze(tmp_path / "run", SPEC)
    assert freeze(tmp_path / "run", SPEC)["sha256"] == a["sha256"]
    other = tmp_path / "other.json"
    d = json.loads(SPEC.read_text())
    d["G4"]["thresholds"]["paired_nll_vs_best_conventional_baseline"] = 0.0
    other.write_text(json.dumps(d))
    with pytest.raises(ConfigError, match="refused"):
        freeze(tmp_path / "run", other)


def test_freezing_after_a_stage_started_is_refused_unless_acknowledged(tmp_path):
    run = tmp_path / "run"
    layout = RunLayout(run)
    layout.root.mkdir(parents=True, exist_ok=True)
    layout.manifest_path("S1").parent.mkdir(parents=True, exist_ok=True)
    layout.write_manifest("S1", {"status": "RUNNING", "inputs": {}, "measurements": {}, "invariants": {}, "claims": []})
    with pytest.raises(ConfigError, match="already started"):
        freeze(run, SPEC)
    rec = freeze(run, SPEC, allow_after_start=True)
    assert rec["pre_registered"] is False and rec["stages_already_started"] == ["S1"]
