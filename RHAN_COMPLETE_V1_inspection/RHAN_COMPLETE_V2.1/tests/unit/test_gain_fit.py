"""D-032: the S4 evidence-gain fit must be identified (bounded, plateau-resolving, deterministic)."""
import numpy as np

from rhan.orchestration.stage_evidence import MAX_GAIN, fit_gain, fit_gain_info


def _data(sep, n=300, k=5, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    Z = rng.normal(size=(n, k))
    Z[np.arange(n), y] += sep
    return Z, y


def test_gain_never_exceeds_the_cap():
    for sep in (0.5, 2.0, 8.0, 40.0):
        Z, y = _data(sep)
        assert fit_gain(Z, y) <= MAX_GAIN + 1e-9


def test_separable_data_resolves_the_plateau_to_a_moderate_gain():
    Z, y = _data(40.0)          # NLL ~ 0 for every large gain: unidentified optimum
    info = fit_gain_info(Z, y)
    assert info["gain"] < 5.0 and info["nll"] < 1e-2


def test_scaling_the_scores_rescales_the_gain_not_the_probabilities():
    Z, y = _data(2.0)
    g1, g2 = fit_gain(Z, y), fit_gain(3.0 * Z, y)
    assert abs(g1 - 3.0 * g2) / g1 < 0.05


def test_fit_is_deterministic():
    Z, y = _data(8.0)
    assert fit_gain(Z, y) == fit_gain(Z, y)
