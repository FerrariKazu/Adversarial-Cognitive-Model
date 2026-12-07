"""Formal invariant tests for the W3 evidence engine (the ten required by the assignment)."""
import itertools
import json

import numpy as np
import pytest

from fixtures import CLASSES, make_record
from rhan.belief import BeliefEngine
from rhan.core import (CalibrationInfo, EvidenceRecord, LatentState, Provenance, ReliabilityStatus, ScoreSet)
from rhan.core.errors import IntegrityError, ProvenanceError, ReliabilityClaimError
from rhan.evidence import DependenceModel, IntegratorConfig, baseline_belief, integrate_set
from rhan.ledger import EvidenceLedger

CFG = IntegratorConfig()
DEP = DependenceModel()


def _set(n=5, seq="s0", label=2, seed0=0):
    return [make_record(label, seq, i, seed=seed0 + i, az=0.6 * i)[0] for i in range(n)]


# 1 -------------------------------------------------------------------- permutation invariance (bitwise)
def test_permutation_invariance_exact():
    recs = _set(5)
    ref = integrate_set(recs, DEP, CFG)
    for perm in itertools.islice(itertools.permutations(range(5)), 40):
        out = integrate_set([recs[i] for i in perm], DEP, CFG)
        assert out.belief_hash == ref.belief_hash
        assert np.array_equal(out.belief, ref.belief) and out.n_eff == ref.n_eff


def test_permutation_invariance_two_sequences():
    recs = _set(3, "a") + _set(3, "b", label=1, seed0=10)
    rng = np.random.default_rng(0)
    ref = integrate_set(recs, DEP, CFG).belief_hash
    for _ in range(25):
        p = rng.permutation(len(recs))
        assert integrate_set([recs[i] for i in p], DEP, CFG).belief_hash == ref


# 2 -------------------------------------------------------------------- exact duplicate invariance
def test_exact_duplicate_invariance():
    recs = _set(4)
    ref = integrate_set(recs, DEP, CFG)
    dup = integrate_set(recs + [recs[1]] * 7 + [recs[3]], DEP, CFG)
    assert dup.belief_hash == ref.belief_hash and dup.n_eff == ref.n_eff
    assert dup.n_input == 4 + 8 and dup.n_unique == 4
    assert any(len(v) > 1 for v in dup.merged_duplicates.values())


def test_duplicate_semantics_require_same_bytes_encoder_head():
    a, _ = make_record(1, seed=1, payload=b"same-bytes")
    b, _ = make_record(1, seed=1, payload=b"same-bytes", model_id="head1")   # different head => NOT a duplicate
    assert a.dedup_key != b.dedup_key
    assert integrate_set([a, b], DEP, CFG).n_unique == 2


# 3 -------------------------------------------------------------------- near-duplicate sensitivity + inflation resistance
def test_near_duplicates_do_not_inflate_confidence():
    base, _ = make_record(2, seed=3, strength=1.0, az=0.0)
    single = integrate_set([base], DEP, CFG)
    # 30 distinct-byte copies of the same view/frame (near duplicates: identical scores, same viewpoint)
    copies = [make_record(2, "s0", 0, seed=3, strength=1.0, az=0.0, payload=f"copy{i}".encode(), model_id="head0")[0]
              for i in range(30)]
    crowd = integrate_set(copies, DEP, CFG)
    naive = baseline_belief("naive_sum", copies, 5)
    assert crowd.n_eff < 1.5, crowd.n_eff                           # ~1 independent observation, not 30
    assert abs(crowd.belief.max() - single.belief.max()) < 0.1      # confidence stays ~ one observation's worth
    assert naive.max() > crowd.belief.max() + 0.1                   # the conventional baseline inflates


def test_independent_observations_add_evidence():
    recs = [make_record(2, f"s{i}", 0, seed=i, strength=0.8, az=i * 1.0, object_id=f"o{i}")[0] for i in range(6)]
    out = integrate_set(recs, DEP, CFG)
    one = integrate_set(recs[:1], DEP, CFG)
    assert out.n_eff > 4.0 and out.belief[2] > one.belief[2]


def test_n_eff_monotone_in_dependence():
    a, _ = make_record(1, seed=1)
    b, _ = make_record(1, seed=2, payload=b"x")
    from rhan.evidence.dependence import DependenceConfig
    neff = []
    for sig in (0.01, 0.35, 5.0):    # increasing viewpoint kernel width => more dependence
        dm = DependenceModel(DependenceConfig(view_sigma_rad=sig))
        a2, _ = make_record(1, "s0", 0, seed=1, az=0.0)
        b2, _ = make_record(1, "s0", 1, seed=2, az=1.0, payload=b"x")
        neff.append(integrate_set([a2, b2], dm, CFG).n_eff)
    assert neff[0] >= neff[1] >= neff[2]


# 4 -------------------------------------------------------------------- image/hash binding
def test_image_hash_binding_verified_against_bytes(tmp_path):
    led = EvidenceLedger(tmp_path / "l.jsonl")
    rec, payload = make_record(1, seed=5)
    led.append_evidence(rec, image_bytes=payload)
    bad, _ = make_record(1, seed=6)
    with pytest.raises(IntegrityError):
        led.append_evidence(bad, image_bytes=b"not the recorded image")
    strict = EvidenceLedger(None, require_image_binding=True)
    with pytest.raises(IntegrityError):
        strict.append_evidence(rec)                                    # bytes missing => refused


def test_audit_time_binding_reverification(tmp_path):
    led = EvidenceLedger(None)
    rec, payload = make_record(1, seed=5)
    led.append_evidence(rec)                                          # unverified at append
    assert led.verify().unverified_image_bindings == 1
    ok = led.verify(resolver=lambda m: (payload, None))
    assert ok.ok and ok.unverified_image_bindings == 0
    bad = led.verify(resolver=lambda m: (b"swapped image", None))
    assert not bad.ok and bad.issues[0]["type"] == "image_hash_mismatch"


# 5/6 ----------------------------------------------------------------- truncation & tampering & re-chaining
def _ledger_with(n, path=None, **kw):
    led = EvidenceLedger(path, **kw)
    for r in _set(n):
        led.append_evidence(r)
    return led


def test_tamper_detected_by_chain():
    led = _ledger_with(4)
    assert led.verify().ok
    led.entries[1]["body"]["record"]["quality"]["quality"] = 0.123
    rep = led.verify()
    assert not rep.ok and any(i["type"] == "hash_mismatch" for i in rep.issues)


def test_truncation_needs_anchor_and_record_count():
    led = _ledger_with(5)
    anchor = led.anchor()
    led.entries = led.entries[:3]                                      # drop newest records
    chain_only = led.verify()
    assert chain_only.ok and chain_only.level == "chain-only" and chain_only.warnings   # honest: NOT detected
    anchored = led.verify(anchor=anchor)
    assert not anchored.ok
    kinds = {i["type"] for i in anchored.issues}
    assert "record_count_mismatch" in kinds and "head_hash_mismatch" in kinds


def test_rechaining_detected_only_with_anchor_or_key():
    key = b"secret-key"
    led = _ledger_with(4, auth_key=key)
    anchor = led.anchor()
    # attacker edits record 1 and recomputes the whole chain (without the key)
    from rhan.ledger.ledger import _entry_hash
    led.entries[1]["body"]["record"]["quality"]["quality"] = 0.5
    prev = led.genesis
    for i, e in enumerate(led.entries):
        e["prev"] = prev
        e["hash"] = _entry_hash(prev, e["kind"], e["i"], e["body"])
        prev = e["hash"]
    assert led.verify().ok                                             # a plain chain cannot see this
    assert not led.verify(anchor=anchor).ok                            # external anchor can
    rep = led.verify(auth_key=key)
    assert not rep.ok and rep.level == "authenticated"                 # HMAC can (macs no longer match)


def test_persistent_ledger_roundtrip_and_anchor_file(tmp_path):
    p, a = tmp_path / "led.jsonl", tmp_path / "anchor.json"
    led = EvidenceLedger(p, ledger_id="t", anchor_path=a)
    for r in _set(3):
        led.append_evidence(r)
    led2 = EvidenceLedger.load(p, ledger_id="t")
    assert led2.head == led.head and len(led2) == 3 and led2.verify().ok
    from rhan.ledger import LedgerAnchor
    assert led2.verify(anchor=LedgerAnchor.from_dict(json.loads(a.read_text()))).ok


# 7/9 ----------------------------------------------------------------- belief recomputation & determinism
def test_belief_recomputation_from_ledger_and_history_verification():
    led = EvidenceLedger(None)
    eng = BeliefEngine(led, CLASSES)
    for r in _set(6):
        eng.add_evidence(r, budget_remaining=3)
    assert eng.verify_history()
    final = eng.history[-1]
    again = BeliefEngine(led, CLASSES).compute()[0]
    assert again.belief_hash == final.belief_hash
    # every snapshot reconstructable from its ledger prefix
    for s in eng.history:
        assert eng.reconstruct(s.ledger_count).belief_hash == s.belief_hash
    # integration events are logged and cite evidence ids
    ev = led.integration_events()
    assert len(ev) == 6 and all(e["evidence_ids"] for e in ev)
    first_id = eng.history[0].evidence_ids[0]
    assert led.integration_history_of(first_id) == list(range(6))


def test_deterministic_belief_revision_under_replay():
    seqs = [make_record(l, "s", i, seed=i, az=i)[0] for i, l in enumerate([2, 2, 3, 3, 3, 2])]
    out = []
    for _ in range(3):
        eng = BeliefEngine(EvidenceLedger(None), CLASSES)
        out.append([eng.add_evidence(r, budget_remaining=2).belief_hash for r in seqs])
    assert out[0] == out[1] == out[2]


def test_set_result_independent_of_arrival_order_even_when_decisions_differ():
    recs = _set(5)
    a = BeliefEngine(EvidenceLedger(None), CLASSES)
    b = BeliefEngine(EvidenceLedger(None), CLASSES)
    for r in recs:
        a.add_evidence(r)
    for r in reversed(recs):
        b.add_evidence(r)
    assert a.history[-1].belief_hash == b.history[-1].belief_hash       # set-level result identical
    # (intermediate beliefs/decisions legitimately differ: sequential history is order dependent)


# 8 ------------------------------------------------------------------- numerical stability
@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e3, 1e5])
def test_numerical_stability_extreme_logits(scale):
    recs = [make_record(i % 5, f"s{i}", 0, seed=i, strength=3.0 * scale, noise=scale, object_id=f"o{i}")[0] for i in range(8)]
    out = integrate_set(recs, DEP, CFG)
    assert np.all(np.isfinite(out.belief)) and abs(out.belief.sum() - 1) < 1e-9 and np.isfinite(out.n_eff)


def test_nonfinite_rejected():
    r, _ = make_record(1)
    bad = EvidenceRecord(r.meta, ScoreSet(np.array([1, np.nan, 0, 0, 0.0]), CLASSES.space_id, "h"), r.uncertainty, r.quality,
                         None, "o", encoder_id="e")
    with pytest.raises((ValueError, TypeError)):
        integrate_set([bad], DEP, CFG)


def test_ill_conditioned_dependence_matrix_still_solves():
    recs = [make_record(2, "s0", i, seed=2, az=0.001 * i, payload=f"p{i}".encode(), object_id="o")[0] for i in range(40)]
    out = integrate_set(recs, DEP, CFG)
    assert np.isfinite(out.n_eff) and 0.5 < out.n_eff < 4


# 10 ------------------------------------------------------------------- no silent use of predictions as evidence
def test_predicted_and_inferred_records_cannot_enter_observed_ledger():
    r, _ = make_record(1)
    for prov in (Provenance.PREDICTED, Provenance.INFERRED, Provenance.SIMULATED):
        rr = EvidenceRecord(r.meta, r.scores, r.uncertainty, r.quality, None, "o", prov, encoder_id="e")
        with pytest.raises(ProvenanceError):
            EvidenceLedger(None).append_evidence(rr)
        with pytest.raises(ProvenanceError):
            integrate_set([rr], DEP, CFG)


def test_simulated_ledger_is_separate_and_observed_rejected_there():
    r, _ = make_record(1)
    sim = EvidenceRecord(r.meta, r.scores, r.uncertainty, r.quality, None, "o", Provenance.SIMULATED, encoder_id="e")
    led = EvidenceLedger(None, allowed={Provenance.SIMULATED})
    led.append_evidence(sim)
    with pytest.raises(ProvenanceError):
        led.append_evidence(r)
    with pytest.raises(ProvenanceError):
        EvidenceLedger(None, allowed={Provenance.PREDICTED})          # cannot even construct a ledger for predictions


def test_latent_state_prediction_never_becomes_evidence():
    st = LatentState(np.zeros((1, 4)), np.ones(5) / 5, provenance=Provenance.PREDICTED)
    with pytest.raises(ProvenanceError):
        st.as_evidence_record()


# calibration claims ---------------------------------------------------------------------------------------
def test_calibrated_claim_requires_certificate():
    sc = ScoreSet(np.arange(5.0), CLASSES.space_id, "h", np.ones(5) / 5, CalibrationInfo("temp", "h", ReliabilityStatus.UNVALIDATED))
    assert not sc.is_calibrated
    with pytest.raises(ReliabilityClaimError):
        sc.calibrated_probs()
    r, _ = make_record(1)
    rec = EvidenceRecord(r.meta, sc, r.uncertainty, r.quality, None, "o", encoder_id="e")
    with pytest.raises(ReliabilityClaimError):
        integrate_set([rec], DEP, IntegratorConfig(score_source="calibrated"))
    # explicit opt-in keeps the result flagged UNVALIDATED
    out = integrate_set([rec], DEP, IntegratorConfig(score_source="calibrated", allow_unvalidated_calibrated=True))
    assert out.reliability == ReliabilityStatus.UNVALIDATED
    ok = ScoreSet(np.arange(5.0), CLASSES.space_id, "h", np.ones(5) / 5, CalibrationInfo("temp", "h", ReliabilityStatus.VALIDATED, "cert1"))
    assert ok.is_calibrated


def test_unvalidated_status_propagates_to_belief():
    out = integrate_set(_set(3), DEP, CFG)
    assert out.reliability == ReliabilityStatus.UNVALIDATED and out.status_reasons
