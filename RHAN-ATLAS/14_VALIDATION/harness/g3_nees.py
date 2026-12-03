"""G3 NEES protocol for the 8-D square-root UKF.

Protocol: 2000 independent trials, 8 degrees of freedom per trial, average
NEES compared with the chi-square(8N)/(8N) 95% interval, and coverage compared
with the binomial 95% interval for a 0.95 in-interval event probability.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binom, chi2

from rhan_atlas.inference.ukf import UKFState, predict, update


def run(trials: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    nees = []
    for _ in range(trials):
        matrix = rng.normal(size=(8, 8))
        prior_cov = matrix @ matrix.T / 5.0 + np.eye(8) * 0.5
        prior_mean = rng.normal(size=8)
        truth = rng.multivariate_normal(prior_mean, prior_cov)
        dt = float(rng.uniform(0.01, 0.5))
        half_life = 2.0
        decay = math.log(2.0) / half_life
        damping = math.exp(-decay * dt)
        gain = (1.0 - damping) / decay
        transition = np.eye(8)
        transition[:4, 4:] = gain * np.eye(4)
        transition[4:, 4:] = damping * np.eye(4)
        process_cov = np.diag(
            np.r_[np.full(4, 0.3 * dt), np.full(4, 0.2 * (1.0 - damping * damping))]
        ) + 1e-12 * np.eye(8)
        truth_next = transition @ truth + rng.multivariate_normal(np.zeros(8), process_cov)
        measurement_cov = np.diag(np.full(4, 0.1))
        measurement = truth_next[:4] + rng.multivariate_normal(np.zeros(4), measurement_cov)
        state = UKFState.from_covariance(prior_mean, prior_cov)
        state = predict(state, dt, q_pos=0.3, q_vel=0.2, half_life_s=half_life)
        state = update(state, measurement, np.log(np.full(4, 0.1))).state
        difference = truth_next - state.mean
        nees.append(float(difference @ np.linalg.solve(state.covariance, difference)))
    nees_array = np.asarray(nees)
    average = float(nees_array.mean())
    average_normalised = average / 8.0
    nees_low = float(chi2.ppf(0.025, 8 * trials) / (8 * trials))
    nees_high = float(chi2.ppf(0.975, 8 * trials) / (8 * trials))
    per_trial_low = float(chi2.ppf(0.025, 8))
    per_trial_high = float(chi2.ppf(0.975, 8))
    coverage = float(np.mean((nees_array >= per_trial_low) & (nees_array <= per_trial_high)))
    coverage_low = float(binom.ppf(0.025, trials, 0.95) / trials)
    coverage_high = float(binom.ppf(0.975, trials, 0.95) / trials)
    return {
        "trials": trials,
        "seed": seed,
        "average_nees": average,
        "average_nees_normalised": average_normalised,
        "average_nees_interval": [nees_low, nees_high],
        "average_nees_pass": nees_low <= average_normalised <= nees_high,
        "coverage": coverage,
        "coverage_interval": [coverage_low, coverage_high],
        "coverage_pass": coverage_low <= coverage <= coverage_high,
        "nees_min": float(nees_array.min()),
        "nees_max": float(nees_array.max()),
    }


def main() -> None:
    report = run()
    out = Path("RHAN-ATLAS/14_VALIDATION/g3_nees_report.json")
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
