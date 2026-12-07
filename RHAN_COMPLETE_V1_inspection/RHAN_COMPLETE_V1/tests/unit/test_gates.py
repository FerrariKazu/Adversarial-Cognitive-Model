"""Gates G0-G10: no numbers ship, nothing can pass without frozen thresholds, the sealed test partition opens once per gate, and reports on
non-final data never count as evidence."""
import re
from pathlib import Path

import numpy as np
import pytest

from rhan.core.errors import ConfigError, GateError
from rhan.evaluation import (GateCriterion, GateSpec, GateStatus, PartitionVault, default_gate_specs, evaluate_gate, minimum_detectable_effect,
                             plan_paired_power)
from rhan.evaluation.stats import CI
from rhan.ledger import EventLog

ROOT = Path(__file__).resolve().parents[2]
NOW = "2026-01-01T00:00:00+00:00"


def ci(est, lo, hi, n=40):
    return CI(est, lo, hi, n, 0.95)


def spec(op="<=", thr=0.0, inv=("a", "b"), min_clusters=20, gate_id="GX"):
    s = GateSpec(gate_id, "toy", "toy", (GateCriterion("m", op),), inv, derivation="UNSPECIFIED")
    return s.freeze({"m": thr}, min_clusters, "preregistered:unit-test") if thr is not None else s


def run(s, m, inv=None, n=40, scope="development", token=None, blockers=()):
    inv = {k: True for k in s.invariants} if inv is None else inv
    return evaluate_gate(s, {"m": m}, inv, n_clusters=n, scope=scope, token=token, open_blockers=blockers, now=NOW)


# ------------------------------------------------------------------------------------------------------ shipped specs
def test_eleven_gates_ship_without_a_single_threshold():
    specs = default_gate_specs()
    assert list(specs) == [f"G{i}" for i in range(11)]
    for g in specs.values():
        assert all(c.threshold is None for c in g.criteria) and g.min_clusters is None and g.derivation == "UNSPECIFIED"
        assert g.invariants and g.comparison and g.title
        if g.criteria:
            assert not g.is_frozen and len(g.missing()) == len(g.criteria) + 2
    assert default_gate_specs()["G0"].is_frozen                      # invariant-only gate: nothing to derive


def test_gate_blockers_refer_to_recorded_blockers():
    recorded = set(re.findall(r"B-\d{3}", (ROOT / "BLOCKERS.md").read_text()))
    for g in default_gate_specs().values():
        assert set(g.requires) <= recorded, (g.gate_id, set(g.requires) - recorded)


def test_a_gate_without_numbers_cannot_pass_however_good_the_metrics_look():
    for g in default_gate_specs().values():
        if not g.criteria:
            continue
        metrics = {c.metric: ci(0.0, 0.0, 0.0) for c in g.criteria}
        for scope in ("development", "smoke"):
            r = evaluate_gate(g, metrics, {k: True for k in g.invariants}, n_clusters=10_000, scope=scope, now=NOW)
            assert r.status == GateStatus.BLOCKED and any("not frozen" in x for x in r.reasons) and not r.counts_as_evidence


def test_every_template_criterion_has_a_direction_and_description():
    for g in default_gate_specs().values():
        for c in g.criteria:
            assert c.op in (">=", "<=") and c.description and c.metric.replace("_", "").isalnum()


# ------------------------------------------------------------------------------------------------------ verdict logic
@pytest.mark.parametrize("op,thr,cis,expected", [
    ("<=", 0.0, ci(-0.2, -0.3, -0.1), GateStatus.PASS), ("<=", 0.0, ci(0.2, 0.1, 0.3), GateStatus.FAIL), ("<=", 0.0, ci(-0.05, -0.2, 0.1), GateStatus.INCONCLUSIVE),
    (">=", 0.1, ci(0.3, 0.2, 0.4), GateStatus.PASS), (">=", 0.1, ci(0.0, -0.1, 0.05), GateStatus.FAIL), (">=", 0.1, ci(0.12, 0.05, 0.2), GateStatus.INCONCLUSIVE)])
def test_verdict_uses_the_conservative_ci_bound(op, thr, cis, expected):
    assert run(spec(op, thr), cis).status == expected


def test_invariants_missing_violated_and_metric_missing():
    s = spec()
    good = ci(-0.2, -0.3, -0.1)
    assert run(s, good, inv={"a": True, "b": False}).status == GateStatus.FAIL                 # an invariant violation fails regardless of the metrics
    assert run(s, good, inv={"a": True}).status == GateStatus.BLOCKED                          # an invariant that was not evaluated blocks
    r = evaluate_gate(s, {}, {"a": True, "b": True}, n_clusters=40, now=NOW)
    assert r.status == GateStatus.BLOCKED and any("not supplied" in x for x in r.reasons)
    assert run(s, good, inv={"a": True, "b": False}).invariants == {"a": True, "b": False}


def test_underpowered_evaluation_is_inconclusive_not_pass():
    r = run(spec(min_clusters=50), ci(-0.2, -0.3, -0.1), n=30)
    assert r.status == GateStatus.INCONCLUSIVE and "underpowered" in " ".join(r.reasons)


def test_plain_numbers_are_accepted_for_deterministic_quantities():
    s = spec(">=", 1.0)
    assert run(s, 1.0).status == GateStatus.PASS and run(s, 0.0).status == GateStatus.FAIL


# ------------------------------------------------------------------------------------------------------ scopes and evidence status
def test_only_final_test_reports_count_as_evidence_and_they_need_a_look_token(tmp_path):
    s = spec()
    good = ci(-0.2, -0.3, -0.1)
    assert run(s, good, scope="development").status == GateStatus.PASS and not run(s, good, scope="development").counts_as_evidence
    assert not run(s, good, scope="smoke").counts_as_evidence
    with pytest.raises(GateError):
        run(s, good, scope="final-test")                                                       # no token
    vault = PartitionVault([f"s{i}" for i in range(30)], "ph", EventLog(log_id="v"))
    vault.freeze(s, "me")
    tok = vault.look(s, who="me")
    r = run(s, good, scope="final-test", token=tok)
    assert r.status == GateStatus.PASS and r.counts_as_evidence
    assert run(s, ci(0.2, 0.1, 0.3), scope="final-test", token=tok).counts_as_evidence        # a FAIL on the test partition is evidence too
    assert not run(s, ci(-0.05, -0.2, 0.1), scope="final-test", token=tok).counts_as_evidence    # inconclusive is not
    with pytest.raises(GateError):
        run(s, good, scope="development", token=tok)                                           # a token cannot be attached to other data
    other = spec(thr=-0.5)
    with pytest.raises(GateError):
        run(other, good, scope="final-test", token=tok)                                        # token is bound to the exact spec hash


def test_open_blockers_block_final_test_verdicts_only(tmp_path):
    s = GateSpec("GB", "t", "t", (GateCriterion("m", "<="),), ("a",), requires=("B-003",)).freeze({"m": 0.0}, 5, "preregistered:t")
    vault = PartitionVault(["a", "b"], "ph", EventLog(log_id="v2"))
    vault.freeze(s)
    tok = vault.look(s)
    r = evaluate_gate(s, {"m": ci(-1, -2, -0.5)}, {"a": True}, n_clusters=10, scope="final-test", token=tok, open_blockers=("B-003", "B-009"), now=NOW)
    assert r.status == GateStatus.BLOCKED and r.open_blockers == ("B-003",) and not r.counts_as_evidence
    d = evaluate_gate(s, {"m": ci(-1, -2, -0.5)}, {"a": True}, n_clusters=10, scope="development", open_blockers=("B-003",), now=NOW)
    assert d.status == GateStatus.PASS


def test_a_declared_resolution_is_carried_by_the_report_and_changes_its_digest():
    """A verdict that depends on somebody's word must carry that word: the report says which blockers were declared resolved, and says they were not verified."""
    s = GateSpec("GB", "t", "t", (GateCriterion("m", "<="),), ("a",), requires=("B-003",)).freeze({"m": 0.0}, 5, "preregistered:t")
    kw = dict(n_clusters=10, scope="development", now=NOW)
    plain = evaluate_gate(s, {"m": ci(-1, -2, -0.5)}, {"a": True}, **kw)
    declared = evaluate_gate(s, {"m": ci(-1, -2, -0.5)}, {"a": True}, declared_resolved=("B-009", "B-003", "B-003"), **kw)
    assert not any("declared resolved" in n for n in plain.notes)
    assert [n for n in declared.notes if "declared resolved" in n] == ["blockers declared resolved by the operator (NOT verified by this tool): B-003, B-009"]
    assert plain.status == declared.status and plain.digest() != declared.digest()


def test_an_unknown_blocker_id_is_a_configuration_error_not_a_silent_no_op():
    from rhan.evaluation.blockers import BLOCKERS, open_blockers
    assert open_blockers() == tuple(sorted(BLOCKERS)) and "B-003" not in open_blockers(["B-003"]) and "B-003" not in open_blockers([" B-003 "])
    with pytest.raises(ConfigError, match="unknown blocker id"):
        open_blockers(["B-003", "B-0003"])


def test_freeze_validation_and_hash_sensitivity():
    t = GateSpec("GT", "t", "t", (GateCriterion("m1", "<="), GateCriterion("m2", ">=")), ("a",))
    with pytest.raises(ConfigError):
        t.freeze({"m1": 0.0}, 10, "preregistered:x")
    with pytest.raises(ConfigError):
        t.freeze({"m1": 0.0, "m2": 1.0}, 10, "made-up")
    with pytest.raises(ConfigError):
        t.freeze({"m1": 0.0, "m2": 1.0}, 1, "preregistered:x")
    a = t.freeze({"m1": 0.0, "m2": 1.0}, 10, "dev-derived:d")
    b = t.freeze({"m1": 0.0, "m2": 1.01}, 10, "dev-derived:d")
    assert a.is_frozen and a.hash() != b.hash() and a.hash() == t.freeze({"m1": 0.0, "m2": 1.0}, 10, "dev-derived:d").hash()
    with pytest.raises(ConfigError):
        GateCriterion("m", "==")
    nan = GateSpec("GN", "t", "t", (GateCriterion("m", "<=", float("nan")),), ("a",), 10, "preregistered:x")
    assert not nan.is_frozen


def test_report_digest_ignores_the_timestamp_but_not_the_content():
    s = spec()
    a = evaluate_gate(s, {"m": ci(-0.2, -0.3, -0.1)}, {"a": True, "b": True}, n_clusters=40, now="t1")
    b = evaluate_gate(s, {"m": ci(-0.2, -0.3, -0.1)}, {"a": True, "b": True}, n_clusters=40, now="t2")
    c = evaluate_gate(s, {"m": ci(-0.2, -0.3, 0.1)}, {"a": True, "b": True}, n_clusters=40, now="t1")
    assert a.digest() == b.digest() != c.digest() and a.to_dict()["status"] == "PASS"


# ------------------------------------------------------------------------------------------------------ the sealed partition
def test_vault_protocol_freeze_before_look_once_per_gate_and_resumable(tmp_path):
    path = tmp_path / "looks.jsonl"
    ids = [f"seq{i}" for i in range(12)]
    s = spec(gate_id="GV")
    v = PartitionVault(ids, "phash", EventLog(path=path, log_id="looks"))
    with pytest.raises(GateError):
        v.look(s)                                                                              # not frozen in the vault yet
    with pytest.raises(GateError):
        v.freeze(GateSpec("GI", "t", "t", (GateCriterion("m", "<="),), ("a",)))                # incomplete spec cannot be frozen
    v.freeze(s, "kazu")
    edited = spec(thr=0.5, gate_id="GV")                                                       # a different threshold is a different spec
    with pytest.raises(GateError):
        v.look(edited)
    tok = v.look(s, who="kazu", purpose="final G-V evaluation")
    assert tok.test_ids == tuple(sorted(ids)) and tok.look_index == 0 and v.looked("GV")
    with pytest.raises(GateError):
        v.look(s)                                                                              # one look per gate
    with pytest.raises(GateError):
        v.freeze(s)                                                                            # and no after-the-fact freezing
    # "session reset": a new vault on the same ledger remembers everything
    v2 = PartitionVault(ids, "phash", EventLog(path=path, log_id="looks"))
    assert v2.looked("GV")
    with pytest.raises(GateError):
        v2.look(s)
    with pytest.raises(GateError):
        PartitionVault(ids[:-1], "phash", EventLog(path=path, log_id="looks"))                 # different ids
    with pytest.raises(GateError):
        PartitionVault(ids, "other-hash", EventLog(path=path, log_id="looks"))                 # different partition hash
    kinds = [e["event"] for e in EventLog(path=path, log_id="looks").events()]
    assert kinds == ["vault_open", "gate_frozen", "gate_look"] and EventLog(path=path, log_id="looks").verify().ok


# ------------------------------------------------------------------------------------------------------ power
def test_power_plan_and_minimum_detectable_effect_are_consistent():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(40), 5)
    diffs = rng.normal(0.0, 0.2, 200) + np.repeat(rng.normal(0.0, 0.1, 40), 5)
    big, small = plan_paired_power(diffs, clusters, 0.10), plan_paired_power(diffs, clusters, 0.05)
    assert small.min_clusters > big.min_clusters >= 2 and big.n_dev_clusters == 40
    mde = minimum_detectable_effect(diffs, clusters, big.min_clusters)
    assert mde <= 0.10 + 1e-9 and mde > 0.10 * 0.9
    assert minimum_detectable_effect(diffs, clusters, 4 * big.min_clusters) == pytest.approx(mde / 2, rel=1e-9)
