"""NON-NORMATIVE acceptance-rule helpers for the G5-v2 open semantics.

Each helper makes one ambiguous acceptance convention explicit and computes it
without choosing for the project owner. Selection between conventions is an
owner decision recorded in the preregistration artifact; this module only
prevents a convention from being applied silently.

Nothing here produces G5 evidence.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from rhan_atlas.evaluation.bootstrap import (
    CategoryBalancedBootstrapResult,
    paired_sequence_bootstrap,
)

AP50_ACCEPTANCE_RULES = (
    "rule_a_lcb_gt_margin",
    "lcb",
    "point_plus_superiority",
)


def ap50_decision(
    *,
    delta_point: float,
    ci_lower: float,
    margin: float,
    rule: str,
) -> dict[str, Any]:
    """Evaluate the AP50 gate under an explicitly named interpretation.

    ``rule="rule_a_lcb_gt_margin"`` (S-09 Rule A) or its legacy alias ``"lcb"``
        Pass iff the one-sided 95% lower confidence bound of the paired ΔAP50
        strictly exceeds the margin. Claim: the improvement over the comparator
        is at least ``margin`` at the stated confidence level.
    ``rule="point_plus_superiority"``
        Pass iff the point estimate reaches the margin and the lower bound
        exceeds zero.
        Claim: the improvement is statistically distinguishable from no
        improvement, and the point estimate meets the practical margin. This is
        a weaker claim about the margin itself.
    """
    if rule not in AP50_ACCEPTANCE_RULES:
        raise ValueError(f"unknown acceptance rule: {rule!r}")
    if rule in ("rule_a_lcb_gt_margin", "lcb"):
        passed = bool(ci_lower > margin)
        claim = "improvement exceeds the margin at the stated confidence level"
    else:
        passed = bool(delta_point >= margin and ci_lower > 0.0)
        claim = "improvement is distinguishable from zero and the point estimate meets the margin"
    return {
        "rule": (
            "rule_a_lcb_gt_margin"
            if rule in ("rule_a_lcb_gt_margin", "lcb")
            else rule
        ),
        "delta_point": float(delta_point),
        "ci_lower": float(ci_lower),
        "margin": float(margin),
        "passed": passed,
        "claim_supported": claim,
        "frozen": False,
    }


def ap50_rule_a_decision(
    bootstrap: CategoryBalancedBootstrapResult,
    *,
    margin: float,
) -> dict[str, Any]:
    """S-09 Rule A on a category-balanced paired bootstrap result.

    Passes only when the one-sided 95% lower confidence bound of the S-02
    category-balanced paired ΔAP50 is strictly greater than ``margin``. The
    returned record carries every field S-09 requires to be serialized: rule
    name, confidence level, resample count, seed, estimand name and bound value.
    The margin is supplied by the frozen preregistration; it is not hardcoded.
    """
    if not np.isfinite(margin):
        raise ValueError("margin must be finite")
    return {
        "rule": "rule_a_lcb_gt_margin",
        "estimand": bootstrap.estimand,
        "delta_point": float(bootstrap.point),
        "lcb95": float(bootstrap.lower),
        "ucb95": float(bootstrap.upper),
        "bound_value": float(bootstrap.lower),
        "bound_quantile": float(bootstrap.bound_quantile),
        "margin": float(margin),
        "passed": bool(bootstrap.lower > margin),
        "confidence_level": float(bootstrap.confidence_level),
        "alpha": float(bootstrap.alpha),
        "sidedness": "one_sided",
        "interval_method": "percentile",
        "n_resamples": int(bootstrap.n_resamples),
        "seed": int(bootstrap.seed),
        "diffs_used_for_bound": int(bootstrap.diffs.size),
    }


def percentile_upper_bound(values: Sequence[float], *, alpha: float = 0.05) -> float:
    """One-sided upper confidence bound at ``1 - alpha`` from a bootstrap sample."""
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError("values must be non-empty")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0,1)")
    return float(np.percentile(arr, 100.0 * (1.0 - alpha)))


def percentile_lower_bound(values: Sequence[float], *, alpha: float = 0.05) -> float:
    """One-sided lower confidence bound at ``1 - alpha`` from a bootstrap sample."""
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError("values must be non-empty")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0,1)")
    return float(np.percentile(arr, 100.0 * alpha))


def ece_acceptance(
    per_sequence_ece: Sequence[float],
    *,
    threshold: float = 0.05,
    rule: str = "point",
    alpha: float = 0.05,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """ECE acceptance under point-estimate or upper-bound interpretation.

    ``rule="point"``  -> pass iff the mean per-sequence ECE is <= threshold.
    ``rule="upper"``  -> pass iff the one-sided (1-alpha) sequence-bootstrap upper
                         bound of the mean per-sequence ECE is <= threshold.
    """
    if rule not in {"point", "upper"}:
        raise ValueError("rule must be 'point' or 'upper'")
    arr = np.asarray(per_sequence_ece, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError("per_sequence_ece must be non-empty")
    point = float(arr.mean())
    rng = np.random.default_rng(seed)
    draws = np.array(
        [float(arr[rng.integers(0, arr.size, size=arr.size)].mean()) for _ in range(n_resamples)],
        dtype=float,
    )
    upper = percentile_upper_bound(draws, alpha=alpha)
    passed = bool(point <= threshold) if rule == "point" else bool(upper <= threshold)
    return {
        "rule": rule,
        "point_ece": point,
        "upper_bound": upper,
        "threshold": float(threshold),
        "alpha": alpha,
        "n_sequences": int(arr.size),
        "n_resamples": n_resamples,
        "passed": passed,
        "frozen": False,
    }


def brier_improvement(
    per_sequence_model_brier: Sequence[float],
    per_sequence_prior_brier: Sequence[float],
    *,
    rule: str = "two_sided",
    alpha: float = 0.05,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired sequence-level Brier improvement decision.

    ``rule="two_sided"`` -> pass iff the two-sided (1-alpha) interval for
                            Brier_model - Brier_prior lies entirely below zero.
    ``rule="one_sided"`` -> pass iff the one-sided (1-alpha) upper bound lies
                            below zero.
    Positive values mean the model is worse than the prior-only reference.
    """
    if rule not in {"two_sided", "one_sided"}:
        raise ValueError("rule must be 'two_sided' or 'one_sided'")
    a = np.asarray(per_sequence_model_brier, dtype=float).ravel()
    b = np.asarray(per_sequence_prior_brier, dtype=float).ravel()
    if a.shape != b.shape or a.size == 0:
        raise ValueError("per-sequence Brier arrays must be non-empty and aligned")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Brier values must be finite")
    diffs = a - b
    rng = np.random.default_rng(seed)
    draws = np.array(
        [
            float(diffs[rng.integers(0, diffs.size, size=diffs.size)].mean())
            for _ in range(n_resamples)
        ],
        dtype=float,
    )
    point = float(diffs.mean())
    result: dict[str, Any] = {
        "rule": rule,
        "delta_brier": point,
        "alpha": alpha,
        "n_sequences": int(diffs.size),
        "n_resamples": n_resamples,
        "frozen": False,
    }
    if rule == "one_sided":
        result["upper"] = percentile_upper_bound(draws, alpha=alpha)
        result["passed"] = bool(result["upper"] < 0.0)
    else:
        interval = paired_sequence_bootstrap(
            a, b, n_resamples=n_resamples, seed=seed, alpha=alpha
        )
        result["lower"] = float(interval["lower"])
        result["upper"] = float(interval["upper"])
        result["passed"] = bool(interval["upper"] < 0.0)
    return result


def calibration_empty_sequence_policy(
    per_sequence_counts: Sequence[int],
    per_sequence_values: Sequence[float],
    *,
    rule: str,
) -> dict[str, Any]:
    """Aggregate per-sequence calibration values under an explicit empty-seq rule.

    ``rule="skip"``  -> sequences with zero emitted candidates do not contribute
                        (current implementation behaviour).
    ``rule="zero"``  -> they contribute a value of 0.0 (i.e. treated as perfectly
                        calibrated), which is the optimistic reading.
    ``rule="undef"`` -> the aggregate is undefined (``None``) if any sequence is
                        empty, forcing an explicit report rather than silent
                        omission or silent perfection.
    """
    counts = list(per_sequence_counts)
    values = list(per_sequence_values)
    if len(counts) != len(values):
        raise ValueError("counts and values must be aligned")
    if rule not in {"skip", "zero", "undef"}:
        raise ValueError("rule must be 'skip', 'zero' or 'undef'")
    kept: list[float] = []
    empty = 0
    for count, value in zip(counts, values):
        if count == 0:
            empty += 1
            if rule == "zero":
                kept.append(0.0)
            elif rule == "undef":
                return {
                    "rule": rule,
                    "aggregate": None,
                    "n_empty_sequences": empty,
                    "n_sequences": len(counts),
                    "frozen": False,
                }
        else:
            kept.append(float(value))
    aggregate = float(np.mean(kept)) if kept else None
    return {
        "rule": rule,
        "aggregate": aggregate,
        "n_empty_sequences": empty,
        "n_sequences": len(counts),
        "frozen": False,
    }
