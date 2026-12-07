import numpy as np
import pytest

from rhan.reliability import (aurc, aurc_optimal, auroc, calibration_report, classwise_ece, ece, reliability_curve, risk_coverage,
                              softmax)


def _sim(n, C, scale, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 2.0, (n, C))
    y = np.array([rng.choice(C, p=p) for p in softmax(z)])
    return z * scale, y, z


def test_softmax_is_stable_and_normalised():
    p = softmax(np.array([[1000.0, 0.0, -1000.0], [-1e4, -1e4, -1e4]]))
    assert np.isfinite(p).all() and np.allclose(p.sum(1), 1.0) and p[0, 0] > 0.999


def test_ece_small_for_calibrated_large_for_overconfident():
    lg, y, z = _sim(20000, 6, 1.0)
    p = softmax(lg)
    assert ece(p.max(1), (p.argmax(1) == y)) < 0.03
    po = softmax(lg * 3.0)
    assert ece(po.max(1), (po.argmax(1) == y)) > 0.10


def test_ece_edge_cases():
    assert np.isnan(ece(np.array([]), np.array([])))
    assert ece(np.ones(10), np.ones(10)) == 0.0
    assert ece(np.ones(10), np.zeros(10)) == pytest.approx(1.0)
    c = np.linspace(0.3, 0.99, 500)
    assert ece(c, (np.random.default_rng(0).random(500) < c).astype(float), mode="equal_width") < 0.1


def test_reliability_curve_shapes():
    lg, y, _ = _sim(2000, 4, 1.0)
    p = softmax(lg)
    rc = reliability_curve(p.max(1), (p.argmax(1) == y).astype(float), 10)
    assert len(rc["conf"]) == len(rc["acc"]) == len(rc["count"]) == 10 and rc["count"].sum() == 2000


def test_aurc_oracle_equals_optimal_and_random_is_worse():
    rng = np.random.default_rng(0)
    corr = (rng.random(2000) < 0.8).astype(float)
    assert aurc(corr + 1e-6 * rng.random(2000), corr) == pytest.approx(aurc_optimal(corr), abs=1e-6)
    assert aurc(rng.random(2000), corr) > aurc_optimal(corr) + 0.05
    assert aurc(rng.random(2000), corr) == pytest.approx(0.2, abs=0.03)


def test_risk_coverage_monotone_coverage_and_final_risk_is_error_rate():
    rng = np.random.default_rng(1)
    s, c = rng.random(500), (rng.random(500) < 0.7).astype(float)
    rc = risk_coverage(s, c)
    assert (np.diff(rc["coverage"]) > 0).all() and rc["coverage"][-1] == 1.0
    assert rc["risk"][-1] == pytest.approx(1 - c.mean())


def test_auroc_known_values():
    assert auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    assert auroc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 0, 1, 1])) == 0.0
    assert auroc(np.ones(6), np.array([0, 0, 0, 1, 1, 1])) == 0.5
    assert np.isnan(auroc(np.ones(3), np.ones(3)))


def test_calibration_report_has_cluster_cis_and_paired_delta():
    lg, y, _ = _sim(3000, 5, 1.0)
    cl = np.arange(3000) % 60
    raw = softmax(lg * 2.5)
    rep = calibration_report(softmax(lg), y, cl, n_boot=200, raw_probs=raw)
    for k in ("accuracy", "nll", "brier", "nll_minus_raw_nll"):
        ci = rep[k]
        assert ci.lo <= ci.estimate <= ci.hi + 1e-9 and ci.n_clusters == 60
    # ECE is a positively biased plug-in statistic: the percentile interval may sit entirely above the estimate.
    # Certificates test the UPPER bound, which is therefore conservative (documented in metrics._ece_ci).
    e = rep["ece"]
    assert e.lo <= e.hi and e.hi >= e.estimate and e.n_clusters == 60
    assert rep["nll_minus_raw_nll"].hi < 0           # calibrated beats the overconfident raw model
    assert 0 <= classwise_ece(softmax(lg), y) < 0.1
