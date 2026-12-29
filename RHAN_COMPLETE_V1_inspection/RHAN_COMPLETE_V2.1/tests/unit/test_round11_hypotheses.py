"""Round 11 unit tests: hypothesis provenance, bake-off alignment/metric, novelty, scale."""
from __future__ import annotations

import numpy as np
import pytest

from rhan.core.errors import ProvenanceError
from rhan.core.provenance import Provenance
from rhan.hypotheses.bakeoff import align_rigid, bakeoff, chamfer_distance
from rhan.hypotheses.generator import Geometry, Hypothesis
from rhan.hypotheses.novelty import (NoveltyDetector, auroc, cluster_disjoint_split,
                                     held_out_evaluation)
from rhan.scale import ReferenceObject, estimate_scale
from rhan.ledger.ledger import EvidenceLedger


def _rotation(axis, angle):
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    return np.array([
        [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
        [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
        [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
    ])


# ---------------------------------------------------------------- provenance
def test_hypothesis_only_accepts_predicted_provenance():
    geom = Geometry(points=np.zeros((3, 3)))
    h = Hypothesis(geometry=geom)
    assert h.provenance == Provenance.PREDICTED
    for bad in (Provenance.OBSERVED, Provenance.INFERRED, Provenance.SIMULATED):
        with pytest.raises((ValueError, ProvenanceError)):
            Hypothesis(geometry=geom, provenance=bad)
        with pytest.raises((ValueError, ProvenanceError)):
            Hypothesis(geometry=geom, provenance=bad.value)
    with pytest.raises((ValueError, ProvenanceError)):
        Hypothesis.from_dict({"geometry": geom.to_dict(), "provenance": "OBSERVED"})
    with pytest.raises((ValueError, ProvenanceError)):
        Hypothesis.from_dict({"geometry": geom.to_dict(), "provenance": "SIMULATED"})
    ok = Hypothesis.from_dict({"geometry": geom.to_dict(), "provenance": "PREDICTED"})
    assert ok.provenance == Provenance.PREDICTED


def test_evidence_ledger_refuses_a_hypothesis():
    from tests.fixtures import make_record
    rec, payload = make_record(0)
    hyp = Hypothesis(geometry=Geometry(points=np.zeros((3, 3))))
    ledger = EvidenceLedger()
    # The hypothesis carries PREDICTED provenance; the evidence ledger must refuse it.
    from dataclasses import replace
    rec_hyp = replace(rec, provenance=hyp.provenance)
    with pytest.raises(ProvenanceError):
        ledger.append_evidence(rec_hyp, image_bytes=payload)
    assert ledger.evidence_count() == 0


# ---------------------------------------------------------------- bake-off
def test_rigid_icp_recovers_known_rotation_and_shift():
    rng = np.random.default_rng(0)
    gt = rng.normal(size=(80, 3))
    R = _rotation(np.array([1.0, 2.0, 3.0]), 0.4)
    pred = (R @ gt.T).T + np.array([0.4, -0.3, 0.2])
    observed = np.zeros(len(gt), dtype=bool)
    observed[:50] = True
    aligned = align_rigid(pred, gt, observed)
    np.testing.assert_allclose(aligned, gt, atol=1e-5)


def test_occluded_chamfer_is_zero_for_a_perfect_prediction():
    rng = np.random.default_rng(1)
    gt = rng.normal(size=(100, 3))
    occ = np.zeros(len(gt), dtype=bool)
    occ[70:] = True
    assert chamfer_distance(gt, gt, occ) == pytest.approx(0.0, abs=1e-12)


def test_bakeoff_aligns_on_observed_region_and_scores_occluded_region():
    rng = np.random.default_rng(2)
    gt = rng.normal(size=(120, 3))
    R = _rotation(np.array([0.0, 0.0, 1.0]), 0.3)
    pred = (R @ gt.T).T + np.array([0.2, 0.1, -0.3])
    observed = np.zeros(len(gt), dtype=bool)
    observed[:80] = True
    occ = ~observed
    rep = bakeoff({"backend": pred}, gt, occlusion_mask=occ)
    s = rep.scores[0]
    assert s.aligned is True
    assert s.full_object == pytest.approx(0.0, abs=1e-5)
    assert s.occluded_region == pytest.approx(0.0, abs=1e-5)


def test_occluded_chamfer_penalises_missing_and_extra_geometry():
    rng = np.random.default_rng(3)
    gt = rng.normal(size=(100, 3))
    occ = np.zeros(len(gt), dtype=bool)
    occ[70:] = True
    missing = gt[:70]                        # visible only, nothing occluded
    extra_pts = gt[occ] + np.array([0.5, 0.0, 0.0])
    extra = np.vstack([gt, extra_pts])
    assert chamfer_distance(missing, gt, occ) > 0
    assert chamfer_distance(extra, gt, occ) > 0


# ---------------------------------------------------------------- novelty
def test_cluster_disjoint_split_shares_no_cluster():
    clusters = [f"c{i // 3}" for i in range(60)]
    train, test = cluster_disjoint_split(clusters, test_size=0.25, seed=1)
    assert len(train) > 0 and len(test) > 0
    assert set(np.asarray(clusters)[train]).isdisjoint(set(np.asarray(clusters)[test]))
    assert set(train).isdisjoint(set(test))


def test_novelty_detector_ranks_outliers_high():
    rng = np.random.default_rng(4)
    train = rng.normal(0.0, 0.1, size=(100, 4))
    test_in = rng.normal(0.0, 0.1, size=(50, 4))
    test_out = rng.normal(5.0, 0.1, size=(50, 4))
    det = NoveltyDetector(k=5).fit(train)
    scores = det.score(np.vstack([test_in, test_out]))
    labels = np.array([0] * 50 + [1] * 50)
    assert auroc(labels, scores) > 0.95
    assert det.evaluate(labels, scores, far=0.05)["detection_rate_at_far"] > 0.9
    res = held_out_evaluation(NoveltyDetector(k=3), train, np.vstack([test_in, test_out]), labels)
    assert res["auroc"] > 0.95


# ---------------------------------------------------------------- scale
def test_scale_weights_are_inverse_variance():
    # Two agreeing references; the precise one has 10x smaller uncertainty, so 100x weight.
    refs = [
        ReferenceObject("a", known_size=1.0, measured_size=1.0, uncertainty=0.20),
        ReferenceObject("b", known_size=1.05, measured_size=1.0, uncertainty=0.02),
    ]
    est = estimate_scale(refs, agreement_tol=0.10)
    assert est.accepted
    # inverse variance: (1/0.04*1.0 + 1/0.0004*1.05) / (1/0.04 + 1/0.0004) = 1.049801...
    assert est.factor == pytest.approx(1.04950495, abs=1e-6)
    assert est.uncertainty == pytest.approx(1.0 / np.sqrt(25.0 + 2500.0), abs=1e-6)


def test_single_reference_is_always_accepted():
    est = estimate_scale([ReferenceObject("a", known_size=0.5, measured_size=2.0, uncertainty=0.0)])
    assert est.accepted and est.references_used == 1
    assert est.factor == pytest.approx(0.25)


def test_scale_abstains_on_missing_uncertainty_or_implausible_size():
    no_unc = [ReferenceObject("a", 1.0, 1.0, 0.0), ReferenceObject("b", 1.01, 1.0, 0.0)]
    est = estimate_scale(no_unc)
    assert not est.accepted and est.factor is None and "uncertainty" in est.reason
    none_unc = [ReferenceObject("a", 1.0, 1.0, None), ReferenceObject("b", 1.01, 1.0, 0.01)]
    est = estimate_scale(none_unc)
    assert not est.accepted and "uncertainty" in est.reason
    for ref in (ReferenceObject("a", 1.0, 0.0, 0.01), ReferenceObject("a", 0.0, 1.0, 0.01),
                ReferenceObject("a", -1.0, 1.0, 0.01), ReferenceObject("a", 1.0, -2.0, 0.01)):
        est = estimate_scale([ref])
        assert not est.accepted and est.factor is None and "implausible" in est.reason
