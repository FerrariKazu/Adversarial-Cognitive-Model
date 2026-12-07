"""Selective prediction: accept the most-confident predictions, abstain on the rest.

``select_threshold_for_risk`` is a fixed-sequence (Learn-then-Test style) procedure: thresholds are scanned from the most
conservative to the least, each tested with a one-sided Clopper-Pearson upper confidence bound on the error rate of the
accepted set; the scan stops at the first failure, which controls the family-wise error at ``delta`` for exchangeable
data.  Frames from one sequence are NOT exchangeable, so counts are divided by the Kish design effect (cluster-aware,
approximate) and the result must be re-checked on a held-out split — it is a threshold *proposal*, not a guarantee.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.stats import beta

from ..evaluation.stats import design_effect


def clopper_pearson_upper(k: float, n: float, delta: float) -> float:
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta.ppf(1 - delta, k + 1, n - k))


@dataclass(frozen=True)
class RiskControlResult:
    threshold: Optional[float]            # accept iff score >= threshold ; None = abstain on everything
    coverage: float
    empirical_risk: float
    risk_upper_bound: float
    target_risk: float
    delta: float
    design_effect: float
    n_calibration: int
    note: str = "threshold proposal from calibration rows; verify on a held-out split. Approximate for clustered data."


def select_threshold_for_risk(score: np.ndarray, correct: np.ndarray, target_risk: float, delta: float = 0.05,
                              clusters: Optional[Sequence] = None, min_accepted: int = 20) -> RiskControlResult:
    score, correct = np.asarray(score, float), np.asarray(correct, float)
    n = len(score)
    deff = design_effect(1.0 - correct, clusters) if clusters is not None else 1.0
    order = np.argsort(-score, kind="stable")
    s_sorted, err = score[order], 1.0 - correct[order]
    cum_err = np.cumsum(err)
    best = None
    for k in range(min_accepted, n + 1):
        if k < n and s_sorted[k - 1] == s_sorted[k]:
            continue                                   # thresholds only between distinct scores
        ub = clopper_pearson_upper(cum_err[k - 1] / deff, k / deff, delta)
        if ub > target_risk:
            break
        best = (k, ub)
    if best is None:
        return RiskControlResult(None, 0.0, float("nan"), float("nan"), target_risk, delta, deff, n)
    k, ub = best
    return RiskControlResult(float(s_sorted[k - 1]), k / n, float(cum_err[k - 1] / k), float(ub), target_risk, delta, deff, n)


def apply_threshold(score: np.ndarray, threshold: Optional[float]) -> np.ndarray:
    return np.zeros(len(score), bool) if threshold is None else np.asarray(score) >= threshold
