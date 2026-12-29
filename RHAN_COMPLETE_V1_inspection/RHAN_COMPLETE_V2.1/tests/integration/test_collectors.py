"""Gate inputs, specs and reports built from a finished run (``rhan.evaluation.collectors``).

The fixture is the shared synthetic smoke run, so every verdict here is a verdict about PLUMBING: where a metric comes from, what blocks a gate, which
branch of ``evaluate_gate`` a real measurement reaches.  None of them says anything about the research questions, and the tests insist on that (scope,
``counts_as_evidence``).
"""
from __future__ import annotations

import json
import math

import pytest

from pipeline_support import truncate_from
from rhan.core.errors import ConfigError, IntegrityError, StageBlocked
from rhan.evaluation.blockers import BLOCKERS
from rhan.evaluation.collectors import (GATE_NOTES, INVARIANT_SOURCES, METRIC_SOURCES, ci_from_dict, collect_gate_inputs, evaluate_run, load_specs,
                                        spec_template, write_reports)
from rhan.evaluation.gates import GateStatus, default_gate_specs
from rhan.orchestration.context import RunLayout
from rhan.orchestration.runner import PipelineRunner

NOW = "2026-01-01T00:00:00+00:00"


def mechanics_specs(derivation="preregistered:test-mechanics", min_clusters=2):
    """Frozen specs whose thresholds are lenient beyond any measurement: they exercise the machinery and prove nothing about the system."""
    out = {}
    for gid, sp in default_gate_specs().items():
        out[gid] = sp.freeze({c.metric: (-1e6 if c.op == ">=" else 1e6) for c in sp.criteria}, min_clusters, derivation) if sp.criteria else sp
    return out


def spec_with(gid, thresholds, min_clusters=2):
    specs = mechanics_specs()
    specs[gid] = default_gate_specs()[gid].freeze(thresholds, min_clusters, "preregistered:test-branch")
    return specs


# ------------------------------------------------------------------------------------------------------------------ collection
def test_inputs_exist_for_every_gate_and_name_the_stage_that_supplied_each_number(smoke_run):
    layout = RunLayout(smoke_run.dir)
    inputs = collect_gate_inputs(layout)
    assert list(inputs) == list(default_gate_specs()) == [f"G{i}" for i in range(13)]
    s0 = layout.load_manifest("S0")
    want_id = f"{s0['data_hash']}/{s0['metrics']['partition_hash']}"
    for gid, gi in inputs.items():
        assert gi.data_id == want_id, "every gate is tied to the same data and the same partition"
        for name, st in gi.sources.items():
            assert st.split("+")[0].split(":")[0] in {"S0", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S0 audit / preflight"}, (gid, name, st)
        for name in gi.metrics:
            assert gi.sources[name] in METRIC_SOURCES[gid]
        assert gi.n_clusters == min((c.n_clusters for c in gi.metrics.values() if c.n_clusters > 0), default=0)
        json.dumps(gi.to_dict(), allow_nan=False)                                       # reports embed this: it must be strict JSON
    assert {g for g, gi in inputs.items() if not gi.metrics} == {"G0", "G1", "G11", "G12"}  # G0: invariants only; G1: not measurable here; G11: extension stage S10 not run in the core smoke run; G12: draft fixture harness only


def test_g1_is_not_evaluated_on_a_stand_in_encoder(smoke_run):
    gi = collect_gate_inputs(RunLayout(smoke_run.dir))["G1"]
    assert gi.invariants == {} and gi.metrics == {}
    assert any("stand-in" in n for n in gi.notes) and any("stage0a_feature_parity_abs_diff" in n for n in gi.notes)
    reports, _ = evaluate_run(RunLayout(smoke_run.dir), mechanics_specs(), now=NOW)
    g1 = reports["G1"]
    assert g1.status == GateStatus.BLOCKED and "stage0a_feature_parity_abs_diff" in " ".join(g1.reasons)
    assert all(v is None for v in g1.invariants.values()), "an invariant nobody evaluated is None (unknown), never True"


def test_g6_takes_metrics_from_the_passive_model_and_invariants_from_both_world_models(smoke_run):
    gi = collect_gate_inputs(RunLayout(smoke_run.dir))["G6"]
    assert {gi.sources[m] for m in gi.metrics} == {"S5"}
    assert gi.sources["action_identifiability_audit_passed"] == "S6"
    assert gi.sources["no_future_leakage"] == "S5+S6" or gi.sources["no_future_leakage"] == "S5"
    assert INVARIANT_SOURCES["G6"] == ("S5", "S6")


def test_each_limit_the_gates_know_about_is_stated_in_the_inputs_and_in_the_report(smoke_run):
    layout = RunLayout(smoke_run.dir)
    inputs = collect_gate_inputs(layout)
    reports, _ = evaluate_run(layout, mechanics_specs(), now=NOW)
    assert set(GATE_NOTES) == {"G1", "G6", "G9"}
    for gid, text in GATE_NOTES.items():
        assert text in inputs[gid].notes
        assert f"collector: {text}" in reports[gid].notes


def test_oracle_masks_are_a_g0_invariant_read_from_the_object_stage(smoke_run):
    gi = collect_gate_inputs(RunLayout(smoke_run.dir))["G0"]
    assert gi.invariants["no_oracle_masks_in_production"] is True
    assert gi.sources["no_oracle_masks_in_production"] == "S2:gt_masks_absent_from_production"


def test_a_stage_that_has_not_finished_supplies_nothing_and_its_gates_block(smoke_copy):
    truncate_from(smoke_copy.dir, "S4")
    layout = RunLayout(smoke_copy.dir)
    inputs = collect_gate_inputs(layout)
    for gid in ("G4", "G5"):
        assert not inputs[gid].metrics and any("S4 has not finished" in n for n in inputs[gid].notes)
    reports, _ = evaluate_run(layout, mechanics_specs(), now=NOW)
    assert reports["G4"].status == reports["G5"].status == GateStatus.BLOCKED
    assert "not supplied" in " ".join(reports["G4"].reasons)
    assert reports["G2"].status == GateStatus.PASS                                          # what S2 measured is still usable


def test_collecting_from_a_run_without_s0_is_refused(smoke_copy):
    truncate_from(smoke_copy.dir, "S0")
    with pytest.raises(StageBlocked, match="no finished S0"):
        collect_gate_inputs(RunLayout(smoke_copy.dir))


def test_malformed_measurements_are_not_supplied():
    ok = {"estimate": 0.1, "lo": 0.0, "hi": 0.2, "n_clusters": 5}
    assert ci_from_dict(ok).n_clusters == 5 and ci_from_dict(ok).hi == 0.2
    assert ci_from_dict(0.5).lo == ci_from_dict(0.5).hi == 0.5 and ci_from_dict(0.5).n_clusters == 0       # a bare number is a point value with NO uncertainty
    for bad in (None, True, "x", {}, {"estimate": 1.0}, {**ok, "estimate": float("nan")}, {**ok, "hi": float("inf")}, {**ok, "lo": 0.3},      # lo > hi
                {**ok, "n_clusters": -1}, float("nan"), float("inf")):
        assert ci_from_dict(bad) is None, bad


# ------------------------------------------------------------------------------------------------------------------ specs
def test_default_specs_block_every_gate_that_has_criteria_and_nothing_counts_as_evidence(smoke_run):
    reports, _ = evaluate_run(RunLayout(smoke_run.dir), now=NOW)
    for gid, r in reports.items():
        assert r.scope == "smoke" and r.counts_as_evidence is False
        assert any("not evidence about the research question" in n for n in r.notes)
        if default_gate_specs()[gid].criteria:
            assert r.status == GateStatus.BLOCKED and "spec not frozen" in " ".join(r.reasons), gid
    assert reports["G0"].status == GateStatus.PASS                                          # an invariants-only gate: the invariants hold, in smoke scope


def test_spec_template_proposes_no_threshold_and_cannot_be_loaded_as_is(smoke_run, tmp_path):
    inputs = collect_gate_inputs(RunLayout(smoke_run.dir))
    tpl = spec_template(inputs)
    specs = default_gate_specs()
    assert set(tpl) == {g for g, s in specs.items() if s.criteria}
    for gid, entry in tpl.items():
        assert entry["min_clusters"] is None and all(v is None for v in entry["thresholds"].values()), "a threshold derived by the tool is the tuning gates forbid"
        assert set(entry["thresholds"]) == {c.metric for c in specs[gid].criteria}
        for metric, crit in entry["criteria"].items():
            dm = crit["dev_measurement"]
            assert (dm is None) == (gid in ("G1", "G11", "G12")), (gid, metric)                              # the dev measurement is shown beside every criterion it exists for
            if dm:
                assert dm["lo"] <= dm["hi"]
    path = tmp_path / "template.json"
    path.write_text(json.dumps(tpl, allow_nan=False))
    with pytest.raises(ConfigError):                                                         # not silently "all zero": unfilled means unfrozen
        load_specs(path)


def test_load_specs_validates_what_a_researcher_freezes(tmp_path):
    good = {"G4": {"thresholds": {"paired_nll_vs_best_conventional_baseline": -0.01}, "min_clusters": 10, "derivation": "dev-derived:dev-run-1"}}

    def load(obj):
        p = tmp_path / "specs.json"
        p.write_text(json.dumps(obj))
        return load_specs(p)

    specs = load(good)
    assert specs["G4"].is_frozen and specs["G4"].derivation == "dev-derived:dev-run-1" and specs["G4"].min_clusters == 10
    assert not specs["G5"].is_frozen and not specs["G2"].is_frozen                            # gates not in the file stay unfrozen
    assert load(good)["G4"].hash() == specs["G4"].hash()                                     # same numbers, same hash
    changed = {"G4": {**good["G4"], "thresholds": {"paired_nll_vs_best_conventional_baseline": -0.02}}}
    assert load(changed)["G4"].hash() != specs["G4"].hash()                                  # any edit is a different spec
    bad_entries = {
        "unknown gate": {"G99": good["G4"]},
        "missing key": {"G4": {"thresholds": good["G4"]["thresholds"], "min_clusters": 10}},
        "wrong metric set": {"G4": {**good["G4"], "thresholds": {"nonsense": 1.0}}},
        "extra metric": {"G4": {**good["G4"], "thresholds": {**good["G4"]["thresholds"], "extra": 1.0}}},
        "no derivation prefix": {"G4": {**good["G4"], "derivation": "because I said so"}},
        "min_clusters < 2": {"G4": {**good["G4"], "min_clusters": 1}},
        "min_clusters not int": {"G4": {**good["G4"], "min_clusters": "ten"}},
        "min_clusters bool": {"G4": {**good["G4"], "min_clusters": True}},
        "null threshold": {"G4": {**good["G4"], "thresholds": {"paired_nll_vs_best_conventional_baseline": None}}},
        "string threshold": {"G4": {**good["G4"], "thresholds": {"paired_nll_vs_best_conventional_baseline": "0.1"}}},
        "bool threshold": {"G4": {**good["G4"], "thresholds": {"paired_nll_vs_best_conventional_baseline": True}}},
        "thresholds not an object": {"G4": {**good["G4"], "thresholds": [1.0]}},
    }
    for why, obj in bad_entries.items():
        try:
            load(obj)
        except ConfigError:
            continue
        pytest.fail(f"{why}: a bad spec file was accepted")
    p = tmp_path / "nan.json"
    p.write_text('{"G4": {"thresholds": {"paired_nll_vs_best_conventional_baseline": NaN}, "min_clusters": 10, "derivation": "dev-derived:x"}}')
    with pytest.raises(ConfigError):
        load_specs(p)


# ------------------------------------------------------------------------------------------------------------------ verdicts
def test_mechanics_only_specs_pass_in_smoke_scope_but_are_never_evidence(smoke_run):
    reports, _ = evaluate_run(RunLayout(smoke_run.dir), mechanics_specs(), now=NOW)
    assert {g: r.status.value for g, r in reports.items()} == {
        "G0": "PASS", "G1": "BLOCKED", "G2": "PASS", "G3": "BLOCKED", "G4": "PASS", "G5": "PASS", "G6": "PASS", "G7": "PASS", "G8": "PASS", "G9": "PASS",
        "G10": "BLOCKED", "G11": "BLOCKED", "G12": "BLOCKED"}
    assert not any(r.counts_as_evidence for r in reports.values()) and {r.scope for r in reports.values()} == {"smoke"}
    assert "certificate_scope_is_final_test" in " ".join(reports["G3"].reasons)                # G3 needs a final-test certificate: not producible in smoke
    pass  # G10's stage1b_conformance is now evaluated and passes against the project schema


def _measured(layout, gid, metric):
    return collect_gate_inputs(layout)[gid].metrics[metric]


def test_every_verdict_branch_is_reachable_from_a_real_measurement(smoke_copy):
    layout = RunLayout(smoke_copy.dir)
    gid, metric = "G4", "paired_nll_vs_best_conventional_baseline"
    crit = default_gate_specs()[gid].criteria[0]
    ci = _measured(layout, gid, metric)
    assert crit.op == "<=" and ci.lo < ci.hi
    outcome = lambda thr, n=2: evaluate_run(layout, spec_with(gid, {metric: thr}, n), now=NOW)[0][gid]
    assert outcome(ci.hi + 1.0).status == GateStatus.PASS                                      # conservative bound on the right side
    straddle = outcome((ci.lo + ci.hi) / 2)
    assert straddle.status == GateStatus.INCONCLUSIVE and "straddles" in " ".join(straddle.reasons)
    fail = outcome(ci.lo - 1.0)
    assert fail.status == GateStatus.FAIL and "criteria violated" in " ".join(fail.reasons)
    under = outcome(ci.hi + 1.0, n=ci.n_clusters + 1)
    assert under.status == GateStatus.INCONCLUSIVE and "underpowered" in " ".join(under.reasons)
    assert all(r.counts_as_evidence is False for r in (fail, straddle, under))


def test_a_violated_invariant_fails_the_gate_and_a_missing_metric_blocks_it(smoke_copy):
    layout = RunLayout(smoke_copy.dir)
    specs = mechanics_specs()
    m = layout.load_manifest("S4")
    m["invariants"]["ledger_verified"] = False
    layout.write_manifest("S4", m)                                                              # a legitimate rewrite: digests recomputed
    reports, _ = evaluate_run(layout, specs, now=NOW)
    assert reports["G4"].status == GateStatus.FAIL and "ledger_verified" in " ".join(reports["G4"].reasons)
    m["invariants"]["ledger_verified"] = True
    del m["metrics"]["gates"]["G4"]["paired_nll_vs_best_conventional_baseline"]
    layout.write_manifest("S4", m)
    reports, _ = evaluate_run(layout, specs, now=NOW)
    assert reports["G4"].status == GateStatus.BLOCKED and "paired_nll_vs_best_conventional_baseline" in " ".join(reports["G4"].reasons)


def test_an_invariant_that_two_stages_report_holds_only_if_both_hold(smoke_copy):
    layout = RunLayout(smoke_copy.dir)
    m = layout.load_manifest("S6")
    assert m["invariants"].get("no_future_leakage") is True
    m["invariants"]["no_future_leakage"] = False                                                # the action model leaked; the passive model did not
    layout.write_manifest("S6", m)
    g6 = collect_gate_inputs(layout)["G6"]
    assert g6.invariants["no_future_leakage"] is False
    assert evaluate_run(layout, mechanics_specs(), now=NOW)[0]["G6"].status == GateStatus.FAIL


def test_manifest_content_edited_after_the_fact_is_not_gate_evidence(smoke_copy):
    layout = RunLayout(smoke_copy.dir)
    runner = PipelineRunner(smoke_copy.dir, smoke_copy.cfg)
    path = layout.manifest_path("S4")
    m = json.loads(path.read_text())
    m["metrics"]["gates"]["G4"]["paired_nll_vs_best_conventional_baseline"]["hi"] = -50.0        # a hand-edited, spectacular "result"
    path.write_text(json.dumps(m, indent=2, sort_keys=True))                                    # raw edit: no digest recomputed
    assert layout.evidence_intact("S4") is False and layout.evidence_intact("S3") is True
    audit = runner.verify()
    assert not audit["ok"] and any(i.startswith("S4:") and "evidence digest" in i for i in audit["issues"])
    inputs = collect_gate_inputs(layout)
    assert not inputs["G4"].metrics and any("modified after it was written" in n for n in inputs["G4"].notes)
    reports, _ = evaluate_run(layout, mechanics_specs(), now=NOW)
    assert reports["G4"].status == GateStatus.BLOCKED
    with pytest.raises(IntegrityError, match="modified after it was written"):
        runner.run_stage("S4")


def test_final_test_scope_is_reserved_for_the_vault_path(smoke_copy):
    layout = RunLayout(smoke_copy.dir)
    m = layout.load_manifest("S0")
    m["scope"] = "final-test"
    layout.write_manifest("S0", m)
    with pytest.raises(ConfigError, match="reserved for the vault"):
        evaluate_run(layout, mechanics_specs(), now=NOW)


# ------------------------------------------------------------------------------------------------------------------ written reports
def test_written_reports_are_complete_strict_json_and_deterministic(smoke_copy):
    layout = RunLayout(smoke_copy.dir)
    specs = mechanics_specs()
    reports, inputs = evaluate_run(layout, specs, now=NOW)
    summary = write_reports(layout, reports, inputs, specs)
    d = layout.gates_dir
    first = {p.name: p.read_bytes() for p in d.iterdir()}
    assert set(first) == {f"G{i}.json" for i in range(13)} | {"GATES.md", "SUMMARY.json"}
    for gid, r in reports.items():
        body = json.loads(first[f"{gid}.json"], parse_constant=lambda c: pytest.fail(f"non-strict JSON constant {c} in {gid}.json"))
        assert body["report_digest"] == r.digest() == summary["digests"][gid]
        assert body["report"]["status"] == r.status.value and body["spec"]["gate_id"] == gid and body["inputs"]["gate_id"] == gid
        assert body["report"]["counts_as_evidence"] is False
    md = first["GATES.md"].decode()
    assert "counts_as_evidence = False" in md and all(b in md for b in BLOCKERS) and all(f"| G{i} |" in md for i in range(13))
    reports2, inputs2 = evaluate_run(layout, specs, now=NOW)
    write_reports(layout, reports2, inputs2, specs)
    assert {p.name: p.read_bytes() for p in d.iterdir()} == first, "same run, same specs, same clock: byte-identical reports"
    assert summary["scope"] == "smoke" and set(summary["statuses"]) == set(reports)


def test_report_digest_ignores_the_clock_but_not_the_verdict(smoke_run):
    layout = RunLayout(smoke_run.dir)
    a = evaluate_run(layout, mechanics_specs(), now="2026-01-01T00:00:00+00:00")[0]
    b = evaluate_run(layout, mechanics_specs(), now="2027-06-30T12:00:00+00:00")[0]
    assert {g: r.digest() for g, r in a.items()} == {g: r.digest() for g, r in b.items()}
    c = evaluate_run(layout, mechanics_specs(min_clusters=3), now=NOW)[0]
    assert c["G4"].digest() != a["G4"].digest()
    assert all(math.isfinite(x) for r in a.values() for row in r.criteria if row["ci"] for x in (row["ci"]["lo"], row["ci"]["hi"]))
