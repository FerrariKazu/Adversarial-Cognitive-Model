"""Long-only pooling (set-gls/2): dependence can only DISCOUNT evidence, never create it.

Regression for a defect found by this project's own S4 checks: the unconstrained GLS (BLUE) solution exploits assumed noise
correlations to 'cancel' shared noise, which yields negative weights and n_eff > K for near-singular correlation structures
(a chain 1~2~3 with rho = 0.7 gives n_eff = 10 for K = 3).  A post-hoc clip-and-rescale kept the inflated n_eff.
"""
from __future__ import annotations

import numpy as np
import pytest

from rhan.evidence.dependence import DependenceEstimate, DependenceModel, IndependentDependence
from rhan.evidence.integrator import (RULE_ID, IntegratorConfig, integrate_set, pooling_weights, repair_correlation)
from fixtures import CLASSES, make_record

CHAIN = np.array([[1, .7, 0], [.7, 1, .7], [0, .7, 1.]])


class FixedDependence(DependenceModel):
    """Test double: returns a prescribed correlation matrix (status FITTED so no 'unfitted' reasons are added)."""

    def __init__(self, rho):
        super().__init__()
        self._rho = np.asarray(rho, float)
        self.status = "FITTED"

    def estimate(self, records, features=None):
        K = len(records)
        r = self._rho[:K, :K]
        return DependenceEstimate(r, r, r, "FITTED", [])


def test_rule_id_marks_the_long_only_rule():
    assert RULE_ID == "set-gls/2"


def test_unconstrained_chain_inflates_and_long_only_does_not():
    S = repair_correlation(CHAIN, 1e-6) + 1e-6 * np.eye(3)
    a_u, constrained_u, _ = pooling_weights(S, long_only=False)
    a_l, constrained_l, fell_back = pooling_weights(S, long_only=True)
    assert a_u.min() < 0 and a_u.sum() > 3.0              # the hazard: negative weights, more 'independent observations' than observations
    assert constrained_l and not fell_back
    assert (a_l >= -1e-12).all() and a_l.sum() <= 3.0 + 1e-9
    assert a_l.sum() == pytest.approx(2.0, abs=1e-3)       # known optimum: observations 1 and 3 are uncorrelated, 2 is redundant with both


def test_long_only_equals_blue_when_the_blue_is_nonnegative():
    K, rho = 5, 0.4
    S = (1 - rho) * np.eye(K) + rho * np.ones((K, K))
    a_u, _, _ = pooling_weights(S, long_only=False)
    a_l, constrained, _ = pooling_weights(S, long_only=True)
    assert not constrained
    np.testing.assert_allclose(a_l, a_u)
    assert a_l.sum() == pytest.approx(K / (1 + (K - 1) * rho))


@pytest.mark.parametrize("seed", range(6))
def test_dependence_never_creates_evidence(seed):
    """n_eff <= sum of per-observation precisions for every non-negative correlation structure (Cauchy-Schwarz bound for long-only weights)."""
    rng = np.random.default_rng(seed)
    for _ in range(150):
        K = int(rng.integers(2, 11))
        A = rng.uniform(0, 1, (K, K))
        A = (A + A.T) / 2
        np.fill_diagonal(A, 1.0)
        R = repair_correlation(A, 1e-6)
        assert np.allclose(R, R.T) and np.allclose(np.diag(R), 1.0) and (R >= -1e-12).all()
        assert np.linalg.eigvalsh(R).min() > 0
        q = rng.uniform(0.05, 1.0, K)
        sd = np.sqrt(1.0 / q)
        S = R * np.outer(sd, sd) + 1e-6 * np.diag(1.0 / q)
        a, _, _ = pooling_weights(S, long_only=True)
        assert (a >= -1e-12).all()
        assert a.sum() <= q.sum() + 1e-9


def test_repair_correlation_is_identity_on_a_valid_matrix():
    R = np.array([[1, .3], [.3, 1.]])
    np.testing.assert_allclose(repair_correlation(R, 1e-6), R, atol=1e-9)


def test_integrate_set_reports_the_constrained_solution_and_never_exceeds_k():
    recs = [make_record(2, f"s{i}", i, seed=i, az=0.5 * i)[0].canonical() for i in range(3)]
    cfg = IntegratorConfig()
    out = integrate_set(recs, FixedDependence(CHAIN), cfg, CLASSES.n)
    assert out.rule_id == RULE_ID and out.weights_constrained
    assert (out.weights >= -1e-12).all()
    assert out.n_eff <= out.n_unique + 1e-9
    abl = integrate_set(recs, FixedDependence(CHAIN), IntegratorConfig(clip_negative_weights=False), CLASSES.n)
    assert abl.n_eff > abl.n_unique                         # the unconstrained ablation arm exposes the hazard
    assert any("UNCONSTRAINED" in r for r in abl.status_reasons)


def test_independent_arm_is_the_quality_weighted_sum():
    recs = [make_record(1, f"s{i}", i, seed=10 + i, quality=q)[0].canonical() for i, q in enumerate((1.0, 0.5, 0.25))]
    out = integrate_set(recs, IndependentDependence(), IntegratorConfig(), CLASSES.n)
    assert out.n_eff == pytest.approx(1.75, rel=1e-3)
    assert out.dependence_status == "INDEPENDENT_ASSUMED"


def test_near_duplicate_override_discounts_a_reobserved_view_but_not_a_distinct_one():
    dep = DependenceModel()
    rng = np.random.default_rng(0)
    f0 = rng.normal(0, 1, 16)
    r0, _ = make_record(1, "s0", 3, seed=1, az=0.2)
    r_copy, _ = make_record(1, "s0", 3, seed=2, az=0.2, payload=b"re-encoded")          # same sequence, frame and camera
    r_other, _ = make_record(1, "s0", 9, seed=3, az=2.0)                                 # distinct frame and camera
    recs = [r0.canonical(), r_copy.canonical(), r_other.canonical()]
    feats = {recs[0].evidence_id: f0, recs[1].evidence_id: f0 + rng.normal(0, 1e-3, 16), recs[2].evidence_id: rng.normal(0, 1, 16)}
    est = dep.estimate(recs, [feats[r.evidence_id] for r in recs])
    assert est.rho[0, 1] == pytest.approx(dep.cfg.rho_max)
    assert est.rho[0, 2] < 0.9
    assert any("near-duplicate" in s for s in est.limitations)
    off = DependenceModel(type(dep.cfg)(near_duplicate_override=False))
    est_off = off.estimate(recs, [feats[r.evidence_id] for r in recs])
    assert est_off.rho[0, 1] <= est.rho[0, 1]
