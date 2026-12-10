"""Selective prediction: accept the most-confident predictions, abstain on the rest.

``select_threshold_for_risk`` is a fixed-sequence (Learn-then-Test style) procedure: thresholds are scanned from the most
conservative to the least, each tested with a one-sided Clopper-Pearson upper confidence bound on the error rate of the
accepted set; the scan stops at the first failure, which controls the family-wise error at ``delta`` for exchangeable
data.  Frames from one sequence are NOT exchangeable, so counts are divided by the Kish design effect (cluster-aware,
approximate) and the result must be re-checked on a held-out split — it is a threshold *proposal*, not a guarantee.

``conformal_risk_threshold`` is Conformal Risk Control (Angelopoulos, Bates, Fisch, Lei, Schuster 2022) with the SEQUENCE as the exchangeable unit:
the loss of a sequence at threshold lam is the fraction of its frames that are accepted AND wrong (monotone non-increasing in lam, in [0, 1]), and
the smallest lam with  n/(n+1) * mean_loss(lam) + 1/(n+1) <= alpha  has E[loss] <= alpha on a fresh exchangeable sequence.  No design-effect
approximation; the finite-sample price (the 1/(n+1) floor) is explicit.  It controls the accepted-and-wrong rate (unconditional); the selective
risk (conditional on acceptance) is that rate divided by the coverage, reported with the result.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.stats import beta

from ..evaluation.stats import design_effect


START_FACTOR = 2.0


def min_effective_n(target_risk: float, delta: float) -> float:
    """Smallest effective sample size at which ZERO observed errors still certify ``target_risk`` (Clopper-Pearson): (1-t)^n <= delta."""
    if not (0.0 < target_risk < 1.0 and 0.0 < delta < 1.0):
        raise ValueError("target_risk and delta must be in (0, 1)")
    return float(np.log(delta) / np.log(1.0 - target_risk))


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
                              clusters: Optional[Sequence] = None, min_accepted: Optional[int] = None) -> RiskControlResult:
    """``min_accepted=None`` (D-033): the scan starts at ceil(START_FACTOR * n0 * m) rows, n0 = ``min_effective_n`` (the size where a clean accepted
    set could first pass) and m the mean rows per cluster (an upper bound on the design effect that uses no labels).  Twice the minimum, so one
    early error does not end the fixed-sequence scan before it has any power.  The old fixed start of 20 rows
    was below the effective size needed whenever clusters were large (60 sequences x 12 frames: 20 rows is ~1.7 effective samples), so the very
    first test failed and the scan stopped: 'abstain on everything' regardless of accuracy."""
    score, correct = np.asarray(score, float), np.asarray(correct, float)
    n = len(score)
    deff = design_effect(1.0 - correct, clusters) if clusters is not None else 1.0
    if min_accepted is None:
        m = n / max(len(set(clusters)), 1) if clusters is not None else 1.0
        min_accepted = int(np.ceil(START_FACTOR * min_effective_n(target_risk, delta) * m))
    min_accepted = int(max(1, min_accepted))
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


@dataclass(frozen=True)
class CRCResult:
    threshold: Optional[float]            # accept iff score >= threshold ; None = abstain on everything (target unattainable at this n)
    alpha: float                          # target bound on E[fraction of a sequence's frames that are accepted AND wrong]
    n_units: int
    sample_size_floor: float              # B/(n+1): the smallest alpha this n can ever certify
    feasible: bool
    calib_accepted_wrong: float           # empirical mean accepted-and-wrong rate (sequence-weighted) at the threshold
    calib_coverage: float
    calib_selective_risk: float           # accepted_wrong / coverage
    guaranteed_selective_risk_at_coverage: float   # alpha / coverage: the selective risk bound implied at the achieved coverage
    note: str


def _units(wrong, clusters):
    if clusters is None:
        return np.arange(len(wrong)), len(wrong)
    uniq = {c: i for i, c in enumerate(dict.fromkeys(clusters))}
    return np.array([uniq[c] for c in clusters]), len(uniq)


def conformal_risk_threshold(score: np.ndarray, correct: np.ndarray, alpha: float, clusters: Optional[Sequence] = None, B: float = 1.0) -> CRCResult:
    """Smallest threshold lam (most coverage) whose conformal-risk-control bound is <= alpha; None when even 'accept nothing' cannot pass."""
    score, wrong = np.asarray(score, float), 1.0 - np.asarray(correct, float)
    if not (alpha > 0):
        raise ValueError("alpha must be > 0")
    unit, n = _units(wrong, clusters)
    floor = B / (n + 1.0)
    counts = np.bincount(unit, minlength=n).astype(float)
    best = None
    for lam in np.unique(score):                               # ascending: smaller lam accepts more; loss is monotone, so the first feasible is the answer
        loss = np.bincount(unit, weights=(score >= lam) * wrong, minlength=n) / counts
        if n / (n + 1.0) * loss.mean() + floor <= alpha + 1e-12:
            best = float(lam)
            break
    if best is None:
        return CRCResult(None, alpha, n, floor, False, 0.0, 0.0, float("nan"), float("nan"),
                         f"infeasible: with n={n} sequences the 1/(n+1) floor is {floor:.4f} and the bound at the most conservative threshold still exceeds "
                         f"alpha={alpha}; alpha needs at least {int(np.ceil(B / alpha)) - 1} calibration sequences even for a perfect classifier")
    acc = score >= best
    loss = np.bincount(unit, weights=acc * wrong, minlength=n) / counts
    cov_unit = np.bincount(unit, weights=acc.astype(float), minlength=n) / counts
    aw, cov = float(loss.mean()), float(cov_unit.mean())
    return CRCResult(best, alpha, n, floor, True, aw, cov, aw / cov if cov > 0 else float("nan"), alpha / cov if cov > 0 else float("nan"),
                     "exchangeability is over SEQUENCES; the bound is on E[accepted-and-wrong frame fraction] for a fresh sequence from the same "
                     "distribution (it is not a statement under distribution shift)")


def apply_threshold(score: np.ndarray, threshold: Optional[float]) -> np.ndarray:
    return np.zeros(len(score), bool) if threshold is None else np.asarray(score) >= threshold
