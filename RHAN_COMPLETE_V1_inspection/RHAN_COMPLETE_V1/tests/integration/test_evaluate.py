"""``evaluate``: the integrated system on DEV (any size, no retraining) and on the sealed TEST partition (one look, through the vault).

The refusal tests matter most: every way of asking for TEST that is not allowed must stop BEFORE the vault is opened, so that a refused request never
costs the look and never reads a TEST id.  Everything here runs on the synthetic smoke fixture, so no report may claim to be evidence.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import rhan.orchestration.evaluate as ev
from pipeline_support import G10_METRICS, evaluated_ids, g10_spec_file, manifests, truncate_from, vault_events
from rhan.core.errors import ConfigError, GateError, StageBlocked
from rhan.evaluation.gates import GateStatus, default_gate_specs
from rhan.ledger.events import EventLog
from rhan.orchestration.context import RunLayout
from rhan.orchestration.evaluate import evaluate_system, open_vault
from rhan.orchestration.runner import PipelineRunner


def test_dev_evaluation_is_read_only_reproducible_and_a_development_verdict(smoke_copy):
    layout = RunLayout(smoke_copy.dir)
    before = manifests(smoke_copy.dir)
    a = evaluate_system(smoke_copy.dir, smoke_copy.cfg, partition="dev", tag="a", sequences=6)
    evaluate_system(smoke_copy.dir, smoke_copy.cfg, partition="dev", tag="b", sequences=6)
    assert a["partition"] == "dev" and a["scope"] == "smoke" and a["counts_as_evidence"] is False and a["n_sequences"] == 6
    assert a["status"] == "BLOCKED" and any("spec not frozen" in r for r in a["reasons"]) and any("stage1b_conformance" in r for r in a["reasons"])
    assert a["invariants"] == {"end_to_end_reproducible": True, "provenance_chain_complete": True, "facade_matches_w5_environment": True}
    assert not (smoke_copy.dir / "vault").exists(), "a DEV evaluation never opens the vault"
    assert manifests(smoke_copy.dir) == before and PipelineRunner(smoke_copy.dir, smoke_copy.cfg).verify()["ok"], "evaluate never touches a stage directory"
    body = lambda tag: {k: v for k, v in json.loads((smoke_copy.dir / "evaluation" / tag / "evaluation.json").read_text()).items() if k != "gate_report"}
    assert body("a") == body("b"), "same run, same sizes: the same numbers"
    rep = json.loads((smoke_copy.dir / "evaluation" / "a" / "G10.json").read_text())
    assert rep["scope"] == "smoke" and rep["counts_as_evidence"] is False and rep["status"] == "BLOCKED"
    assert layout.load_manifest("S9")["status"] == "DONE"


def test_dev_evaluation_replays_only_dev_sequences(smoke_copy):
    evaluate_system(smoke_copy.dir, smoke_copy.cfg, partition="dev", tag="ids", sequences=8)
    splits = json.loads((RunLayout(smoke_copy.dir).stage_dir("S0") / "splits.json").read_text())["roles"]
    seen = evaluated_ids(smoke_copy.dir / "evaluation" / "ids")
    assert len(seen) == 8
    assert seen <= set(splits["dev"]), "the DEV-eval half only"
    assert not seen & (set(splits["test"]) | set(splits["train"]) | set(splits["calib"]))
    assert 0 < len({p.name for p in (smoke_copy.dir / "evaluation" / "ids" / "traces").glob("*.json")}) <= 3        # audit examples: the first planned episodes


def test_a_larger_dev_evaluation_needs_no_retraining(smoke_copy):
    big = evaluate_system(smoke_copy.dir, smoke_copy.cfg, partition="dev", tag="big", sequences=12, budget=4.0, max_views=5)
    assert big["n_sequences"] == 12
    cfg = json.loads((smoke_copy.dir / "evaluation" / "big" / "evaluation.json").read_text())["config"]
    assert cfg["system_sequences"] == 12 and cfg["budget"] == 4.0 and cfg["max_views"] == 5
    assert RunLayout(smoke_copy.dir).summary() == {s: "DONE" for s in RunLayout(smoke_copy.dir).summary()}


def test_every_refused_request_for_test_leaves_the_vault_unopened(smoke_copy, tmp_path):
    run, cfg = smoke_copy.dir, smoke_copy.cfg
    spec_file = g10_spec_file(tmp_path)
    with pytest.raises(GateError, match="G10 spec is not frozen"):                           # no spec at all
        evaluate_system(run, cfg, partition="test", confirm_single_look=True)
    with pytest.raises(GateError, match="G10 spec is not frozen"):                           # a spec that freezes some other gate
        other = tmp_path / "g4.json"
        other.write_text(json.dumps({"G4": {"thresholds": {"paired_nll_vs_best_conventional_baseline": 1.0}, "min_clusters": 4, "derivation": "dev-derived:x"}}))
        evaluate_system(run, cfg, partition="test", specs_path=other, confirm_single_look=True)
    with pytest.raises(GateError, match="ONE look"):                                         # frozen, but the single look is not confirmed
        evaluate_system(run, cfg, partition="test", specs_path=spec_file)
    with pytest.raises(ConfigError, match="partition"):
        evaluate_system(run, cfg, partition="validation")
    assert not (Path(run) / "vault").exists() and not (Path(run) / "evaluation" / "final-test").exists()
    truncate_from(run, "S7")
    with pytest.raises(StageBlocked):                                                        # a stage the evaluation needs is missing
        evaluate_system(run, cfg, partition="test", specs_path=spec_file, confirm_single_look=True)
    assert not (Path(run) / "vault").exists()


def test_a_fixture_run_takes_one_look_and_its_report_stays_smoke(smoke_copy, tmp_path):
    run, cfg = smoke_copy.dir, smoke_copy.cfg
    spec_file = g10_spec_file(tmp_path)
    res = evaluate_system(run, cfg, partition="test", specs_path=spec_file, confirm_single_look=True, who="tester")
    assert res["partition"] == "test" and res["scope"] == "smoke" and res["counts_as_evidence"] is False and res["status"] == "BLOCKED"
    assert "stage1b_conformance" in " ".join(res["reasons"])
    body = json.loads((Path(res["out_dir"]) / "evaluation.json").read_text())
    assert body["scope"] == "smoke" and any("cannot count as evidence" in n for n in body["notes"]) and any("vault look #0" in n for n in body["notes"])
    assert not (Path(res["out_dir"]) / "_dry_run").exists(), "the dry-run directory is removed"
    events, log = vault_events(run)
    assert events == ["vault_open", "gate_frozen", "gate_look"] and log.verify().ok
    splits = json.loads((RunLayout(run).stage_dir("S0") / "splits.json").read_text())["roles"]
    seen = evaluated_ids(Path(res["out_dir"]))
    assert seen and seen <= set(splits["test"]), "the final evaluation replays TEST sequences and nothing else"
    assert len(seen) == res["n_sequences"]
    # the look is gone: the same spec again, and a different spec, are both refused, and neither adds anything to the ledger
    with pytest.raises(GateError, match="already been looked at"):
        evaluate_system(run, cfg, partition="test", specs_path=spec_file, confirm_single_look=True)
    with pytest.raises(GateError, match="already looked at|later freeze proves nothing"):
        evaluate_system(run, cfg, partition="test", specs_path=g10_spec_file(tmp_path, threshold=0.5, name="other.json"), confirm_single_look=True)
    assert vault_events(run)[0] == events
    reopened = open_vault(RunLayout(run))                                                     # a new session replays the ledger: the look is remembered
    assert reopened.looked("G10") and not reopened.looked("G4")


def test_the_vault_ledger_is_tamper_evident_and_fails_closed(smoke_copy, tmp_path):
    run = smoke_copy.dir
    res = evaluate_system(run, smoke_copy.cfg, partition="test", specs_path=g10_spec_file(tmp_path), confirm_single_look=True)
    assert res["vault"]["records"] == 3 and res["vault"]["looked_gates"] == ["G10"]
    ledger, anchor = run / "vault" / "ledger.jsonl", run / "vault" / "ledger.anchor.json"
    assert res["vault"]["head"] == EventLog(ledger, log_id="vault").head and anchor.exists()
    good = ledger.read_text()
    lines = good.splitlines()
    assert len(lines) == 3 and open_vault(RunLayout(run)).looked("G10")
    # 1. an edited record breaks the chain
    ledger.write_text(good.replace('"who":"unknown"', '"who":"somebody-else"').replace('"purpose"', '"purpose2"'))
    with pytest.raises(GateError, match="fails verification"):
        open_vault(RunLayout(run))
    # 2. "the look never happened": a truncated ledger is still a valid chain, but the anchor written with every append exposes it
    ledger.write_text("\n".join(lines[:-1]) + "\n")
    assert EventLog(ledger, log_id="vault").verify().ok, "chain-only verification cannot see truncation"
    with pytest.raises(GateError, match="fails verification"):
        open_vault(RunLayout(run))
    # 3. an intact ledger opens again
    ledger.write_text(good)
    assert open_vault(RunLayout(run)).looked("G10")


def test_the_vault_is_bookkeeping_not_access_control(smoke_copy, tmp_path):
    """Whoever can delete the vault directory can reset the look.  This is a documented limit (LIMITATIONS.md), asserted here so that it can never be
    quietly implied away: the ledger head reported at each look is what makes deletion detectable, but only if it is recorded elsewhere."""
    import shutil
    run = smoke_copy.dir
    spec_file = g10_spec_file(tmp_path)
    first = evaluate_system(run, smoke_copy.cfg, partition="test", specs_path=spec_file, confirm_single_look=True)
    shutil.rmtree(run / "vault")
    second = evaluate_system(run, smoke_copy.cfg, partition="test", specs_path=spec_file, confirm_single_look=True)
    assert first["vault"]["records"] == second["vault"]["records"] == 3          # a second "first" look succeeded: nothing in the directory could prevent it
    assert first["vault"]["head"] != second["vault"]["head"], "...but the head hash recorded at the first look no longer matches: that is the detectable trace"


def test_final_test_reports_honour_open_blockers_even_for_a_development_run(smoke_run, tmp_path, monkeypatch):
    """A development-scope run is the only one whose TEST report is labelled final-test.  The fixture cannot be one, so the S0 scope is faked for this test
    ALONE: what is checked is the report logic (token attached, blockers honoured), not any claim about the data."""
    class DevScope(RunLayout):
        def load_manifest(self, stage_id):
            m = super().load_manifest(stage_id)
            return {**m, "scope": "development"} if stage_id == "S0" and m is not None else m

    run = smoke_run.copy_to(tmp_path / "dev_double")
    monkeypatch.setattr(ev, "RunLayout", DevScope)
    res = evaluate_system(run.dir, run.cfg, partition="test", specs_path=g10_spec_file(tmp_path), confirm_single_look=True, who="tester")
    assert res["scope"] == "final-test" and res["status"] == "BLOCKED" and res["counts_as_evidence"] is False
    reasons = " ".join(res["reasons"])
    assert "open blockers prevent a real-data verdict: B-001, B-009" in reasons and "stage1b_conformance" in reasons
    rep = json.loads((Path(res["out_dir"]) / "G10.json").read_text())
    assert rep["scope"] == "final-test" and rep["open_blockers"] == ["B-001", "B-009"]
    assert default_gate_specs()["G10"].requires == ("B-001", "B-009")


def test_real_data_labelled_smoke_is_refused_before_the_look_is_spent(smoke_run, tmp_path):
    """Real data under scope=smoke: TEST is released only to development-scope runs, so a look is never burned on a run that could not count."""
    run = smoke_run.copy_to(tmp_path / "real_smoke")
    d = json.loads(json.dumps(run.cfg.to_dict()))
    d["data"] = {"kind": "co3d", "scope": "smoke", "data_root": "/nonexistent", "encoder": "dinov2-b14"}
    from rhan.orchestration.configs import RunConfig
    real_cfg = RunConfig.from_dict(d)
    assert real_cfg.data_config().kind == "co3d" and real_cfg.data_config().scope == "smoke"
    with pytest.raises(GateError, match="released only to development-scope runs"):
        evaluate_system(run.dir, real_cfg, partition="test", specs_path=g10_spec_file(tmp_path), confirm_single_look=True)
    assert not (run.dir / "vault").exists()


def test_the_sealed_partition_never_reaches_the_gate_machinery_without_a_token(smoke_run):
    """``evaluate_gate`` itself: final-test needs the look token for exactly the frozen spec; development/smoke refuse a token."""
    from rhan.evaluation.gates import evaluate_gate
    spec = default_gate_specs()["G10"].freeze({m: 1.0 for m in G10_METRICS}, 2, "preregistered:t")
    with pytest.raises(GateError, match="look token"):
        evaluate_gate(spec, {}, {}, n_clusters=3, scope="final-test")
    rep = evaluate_gate(spec, {}, {}, n_clusters=3, scope="smoke")
    assert rep.status == GateStatus.BLOCKED and rep.counts_as_evidence is False
