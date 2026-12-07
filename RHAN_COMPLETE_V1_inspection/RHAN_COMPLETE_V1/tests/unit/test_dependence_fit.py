"""Dependence model: fitting, monotone prior, persistence, and the structural near-duplicate rule."""
from __future__ import annotations

import numpy as np

from rhan.evidence.dependence import (COV_NAMES, DependenceConfig, DependenceModel, IndependentDependence, N_COV, fit_dependence,
                                      residual_correlation_targets)


def _synthetic_pairs(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, N_COV))
    X[:, 3] = (rng.uniform(size=n) < 0.5).astype(float)            # same_sequence is binary
    z = -3.0 + 4.0 * X[:, 0] + 2.0 * X[:, 2]
    rho = 0.999 / (1 + np.exp(-z))
    target = np.clip(rho + rng.normal(0, 0.03, n), 0, 1)
    return X, target


def test_fit_recovers_the_direction_of_the_relationship_and_beats_the_prior():
    X, t = _synthetic_pairs()
    m = fit_dependence(X, t, DependenceConfig(), n_boot=20, seed=1, partition_id="unit")
    assert m.status == "FITTED" and m.fit_info["n_pairs"] == len(t)
    assert m.coef[1 + COV_NAMES.index("cos_feat")] > 1.0
    assert m.coef[1 + COV_NAMES.index("temporal_prox")] > 0.5
    prior = DependenceModel()
    rmse_prior = float(np.sqrt(np.mean((prior.rho_from_cov(X) - t) ** 2)))
    assert m.fit_info["rmse_vs_target"] < rmse_prior


def test_monotone_fit_has_nonnegative_covariate_coefficients_even_for_adversarial_targets():
    X, t = _synthetic_pairs()
    t_rev = 0.9 - 0.8 * X[:, 0]                                    # target DEcreasing in similarity: a monotone model must not follow it
    m = fit_dependence(X, np.clip(t_rev, 0, 1), DependenceConfig(), n_boot=0, seed=1, monotone=True)
    assert (m.coef[1:] >= -1e-12).all()
    assert m.fit_info["monotone"] is True


def test_save_load_roundtrip_preserves_predictions(tmp_path):
    X, t = _synthetic_pairs(200)
    m = fit_dependence(X, t, DependenceConfig(), n_boot=5, seed=2, feature_mean=np.arange(4.0))
    m.save(tmp_path / "dep.json")
    m2 = DependenceModel.load(tmp_path / "dep.json")
    np.testing.assert_allclose(m.rho_from_cov(X), m2.rho_from_cov(X))
    assert m2.status == "FITTED" and np.allclose(m2.feature_mean, np.arange(4.0))
    assert m2.cfg.near_duplicate_override == m.cfg.near_duplicate_override


def test_residual_targets_are_high_for_shared_errors_and_low_for_unrelated_ones():
    rng = np.random.default_rng(0)
    P, C = 40, 4
    y = np.repeat(np.arange(C), P // C)                            # class of pair p
    mu = np.eye(C) * 3.0
    shared = rng.normal(0, 1, (P, C))                              # the SAME mistake made on both views of pair p
    s = np.zeros((2 * P, C))
    for p in range(P):
        s[2 * p] = mu[y[p]] + shared[p] + rng.normal(0, 0.1, C)
        s[2 * p + 1] = mu[y[p]] + shared[p] + rng.normal(0, 0.1, C)
    labels = np.repeat(y, 2)
    same = np.array([[2 * p, 2 * p + 1] for p in range(P)])
    cross = np.array([[2 * p, 2 * ((p + 7) % P) + 1] for p in range(P)])
    t_same, t_cross = residual_correlation_targets(s, labels, same), residual_correlation_targets(s, labels, cross)
    assert ((t_same >= 0) & (t_same <= 1)).all() and ((t_cross >= 0) & (t_cross <= 1)).all()
    assert t_same.mean() > 0.8 and t_cross.mean() < 0.5


def test_independent_dependence_is_identity():
    est = IndependentDependence().estimate([None] * 4)
    np.testing.assert_array_equal(est.rho, np.eye(4))
