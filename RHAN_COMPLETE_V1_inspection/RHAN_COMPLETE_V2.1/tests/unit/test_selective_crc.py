"""D-033: selective-risk start point is label-independent; conformal risk control holds on fresh sequences (Monte-Carlo)."""
import numpy as np

from rhan.reliability.selective import conformal_risk_threshold, min_effective_n, select_threshold_for_risk


def _sequences(rng, G, m=12, a=6.0, b=1.0):
    p = rng.beta(a, b, G)                                       # per-sequence difficulty: frames of a sequence share it (clustered errors)
    cl = np.repeat(np.arange(G), m)
    pr = p[cl]
    correct = (rng.random(G * m) < pr).astype(float)
    score = pr + rng.normal(0, 0.1, G * m)
    return score, correct, list(cl)


def test_large_clusters_no_longer_force_abstain_on_everything():
    rng = np.random.default_rng(0)
    score, correct, cl = _sequences(rng, 60, a=30.0, b=1.0)    # ~97% accurate
    r = select_threshold_for_risk(score, correct, 0.20, 0.10, cl)
    assert r.threshold is not None and r.coverage > 0.5


def test_start_point_uses_no_labels():
    rng = np.random.default_rng(1)
    score, correct, cl = _sequences(rng, 60)
    a = select_threshold_for_risk(score, correct, 0.2, 0.1, cl)
    b = select_threshold_for_risk(score, np.ones_like(correct), 0.2, 0.1, cl)     # different labels, same clusters
    assert a.n_calibration == b.n_calibration                                      # the scan's configuration came from n and cluster sizes only
    assert min_effective_n(0.2, 0.1) < 11


def test_crc_is_infeasible_below_the_sample_size_floor():
    rng = np.random.default_rng(2)
    score, correct, cl = _sequences(rng, 30, a=60.0)
    r = conformal_risk_threshold(score, correct, 0.01, cl)
    assert not r.feasible and r.threshold is None and r.sample_size_floor > 0.01 and "calibration sequences" in r.note


def test_crc_keeps_accepted_and_wrong_rate_below_alpha_on_fresh_sequences():
    rng = np.random.default_rng(3)
    alpha, G, trials, viol_rates = 0.08, 80, 120, []
    for _ in range(trials):
        s, c, cl = _sequences(rng, G)
        r = conformal_risk_threshold(s, c, alpha, cl)
        if r.threshold is None:
            viol_rates.append(0.0)
            continue
        s2, c2, cl2 = _sequences(rng, 400)                      # a large fresh draw approximates the population risk
        viol_rates.append(float((((s2 >= r.threshold) & (c2 == 0)).mean())))
    assert np.mean(viol_rates) <= alpha + 0.01                   # CRC bounds the EXPECTED risk; allow Monte-Carlo slack


def test_crc_selective_risk_is_reported_consistently():
    rng = np.random.default_rng(4)
    s, c, cl = _sequences(rng, 80)
    r = conformal_risk_threshold(s, c, 0.1, cl)
    assert r.feasible and abs(r.calib_selective_risk - r.calib_accepted_wrong / r.calib_coverage) < 1e-9


# ------------------------------------------------------------------------------------------------------------------ D-036 mixture control
def _mix_data(rng, G=100, m=12):
    cl = np.repeat(np.arange(G), m)
    p = rng.beta(20, 1, G)[cl]
    corr = (rng.random(G * m) < p).astype(float)
    sc = p + rng.normal(0, 0.05, G * m)
    cln = np.repeat(np.arange(G), m)
    scn = rng.beta(3, 3, G)[cln] * 0.8 + rng.normal(0, 0.05, G * m)
    return sc, corr, list(cl), scn, list(cln)


def test_mixture_threshold_rejects_novel_rows_that_in_distribution_control_lets_through():
    from rhan.reliability.selective import mixture_risk_threshold
    rng = np.random.default_rng(5)
    sc, corr, cl, scn, cln = _mix_data(rng)
    in_only = conformal_risk_threshold(sc, corr, 0.16, cl)
    mix = mixture_risk_threshold(sc, corr, cl, scn, cln, 0.1, 0.05)
    assert mix.feasible and mix.threshold >= in_only.threshold
    assert (scn >= mix.threshold).mean() < (scn >= in_only.threshold).mean()


def test_mixture_threshold_is_monotone_in_the_novelty_prior_and_reports_infeasibility():
    from rhan.reliability.selective import mixture_risk_threshold
    rng = np.random.default_rng(6)
    sc, corr, cl, scn, cln = _mix_data(rng)
    t = [mixture_risk_threshold(sc, corr, cl, scn, cln, pr, 0.08).threshold for pr in (0.05, 0.2, 0.5)]
    assert all(x is not None for x in t) and t[0] <= t[1] + 1e-12 <= t[2] + 2e-12
    r = mixture_risk_threshold(sc, corr, cl, scn, cln, 0.1, 0.001)
    assert not r.feasible and r.threshold is None and "floor" in r.note
