"""Planning simulation for G5 power under the S-02/S-09 bootstrap gate.

This is planning arithmetic and simulation only. It is not G5 evidence, does not
use confirmatory data, and does not freeze anything. It reproduces the S-09
category-stratified paired bootstrap as a Monte Carlo power study so that the
normal approximation in power.py can be compared against the actual gate.

Design effect: category stratification is the design and is handled by the
two-stage estimator, not by a design effect. No clustering within category is
assumed; a design effect is only meaningful where a defensible dependence model
exists, and none is available here. DE is therefore fixed at 1.0 and is not
tuned to improve power.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from statistics import NormalDist


@dataclass
class PowerSimulationResult:
    delta_true: float
    sigma: float
    n_per_category: dict[str, int]
    n_datasets: int
    n_resamples: int
    seed: int
    margin: float
    passes: int
    power: float
    power_ci_low: float
    power_ci_high: float
    normal_approx_power: float
    normal_approx_se: float
    per_dataset_lcb_mean: float
    per_dataset_lcb_sd: float


def _wilson_ci(passes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    p = passes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    # Enforce containment even when p is exactly 0 or 1 and the Wilson arithmetic
    # lands a floating-point hair outside the point estimate.
    return min(max(0.0, centre - half), p), max(min(1.0, centre + half), p)


def bootstrap_lcb_for_dataset(
    category_diffs: Mapping[str, np.ndarray],
    *,
    n_resamples: int,
    rng: np.random.Generator,
    alpha: float = 0.05,
) -> float:
    """One dataset's bootstrap LCB95 under the S-02/S-09 procedure."""
    evaluable = sorted(category_diffs)
    reps = np.empty(n_resamples, dtype=float)
    for r in range(n_resamples):
        total = 0.0
        for category in evaluable:
            d = category_diffs[category]
            n = d.size
            idx = rng.integers(0, n, size=n)
            total += float(d[idx].mean())
        reps[r] = total / len(evaluable)
    return float(np.percentile(reps, 100.0 * alpha))


def simulate_power(
    *,
    n_per_category: Mapping[str, int],
    delta_true: float,
    sigma: float | Sequence[float],
    n_datasets: int = 300,
    n_resamples: int = 200,
    seed: int = 0,
    margin: float = 0.10,
    alpha: float = 0.05,
    per_category_delta: Mapping[str, float] | None = None,
    per_category_sigma: Mapping[str, float] | None = None,
) -> PowerSimulationResult:
    """Monte Carlo power for the bootstrap gate.

    Generates paired per-sequence differences per category, runs the S-09
    bootstrap on each simulated dataset, and reports the fraction whose LCB95
    exceeds the margin. Also reports the normal-approximation power for the same
    inputs (DE = 1.0) for comparison.
    """
    categories = sorted(n_per_category)
    if per_category_delta is None:
        per_category_delta = {c: float(delta_true) for c in categories}
    if isinstance(sigma, (list, tuple)):
        if per_category_sigma is None:
            per_category_sigma = {c: float(sigma[i]) for i, c in enumerate(categories)}
    if per_category_sigma is None:
        per_category_sigma = {c: float(sigma) for c in categories}

    n_map = {c: int(n_per_category[c]) for c in categories}
    for c in categories:
        if n_map[c] < 1:
            raise ValueError(f"n_per_category[{c!r}] must be >= 1")

    rng = np.random.default_rng(seed)
    passes = 0
    lcbs: list[float] = []
    for _ in range(n_datasets):
        cat_diffs: dict[str, np.ndarray] = {}
        for c in categories:
            mu = float(per_category_delta[c])
            sd = float(per_category_sigma[c])
            cat_diffs[c] = rng.normal(loc=mu, scale=sd, size=n_map[c])
        lcb = bootstrap_lcb_for_dataset(cat_diffs, n_resamples=n_resamples, rng=rng, alpha=alpha)
        lcbs.append(lcb)
        if lcb > margin:
            passes += 1

    power = passes / n_datasets
    ci_lo, ci_hi = _wilson_ci(passes, n_datasets)

    # Normal approximation (DE = 1.0) for comparison.
    k = len(categories)
    var_term = sum(per_category_sigma[c] ** 2 / n_map[c] for c in categories)
    se = math.sqrt(var_term) / k
    z_alpha = NormalDist().inv_cdf(1.0 - alpha)
    z_power_norm = (delta_true - margin) / se - z_alpha
    normal_power = float(NormalDist().cdf(z_power_norm))

    return PowerSimulationResult(
        delta_true=float(delta_true),
        sigma=float(sigma) if not isinstance(sigma, (list, tuple)) else float(np.mean(list(sigma))),
        n_per_category=n_map,
        n_datasets=n_datasets,
        n_resamples=n_resamples,
        seed=seed,
        margin=margin,
        passes=passes,
        power=power,
        power_ci_low=ci_lo,
        power_ci_high=ci_hi,
        normal_approx_power=normal_power,
        normal_approx_se=se,
        per_dataset_lcb_mean=float(np.mean(lcbs)),
        per_dataset_lcb_sd=float(np.std(lcbs, ddof=1)),
    )


def _draw_differences(
    rng: np.random.Generator,
    *,
    loc: float,
    scale: float,
    size: int,
    distribution: Mapping[str, Any] | None,
) -> np.ndarray:
    """Draw paired per-sequence differences under a stated family.

    ``normal`` is the planning default. ``skewnorm`` and ``student_t`` exist to test
    whether the bootstrap gate's boundary behaviour depends on distributional shape;
    both are standardised to mean ``loc`` and standard deviation ``scale`` so the
    only thing that changes is shape (and, for the t family, tail weight).
    """
    family = (distribution or {}).get("family", "normal")
    if family == "normal":
        return rng.normal(loc=loc, scale=scale, size=size)
    if family == "skewnorm":
        from scipy.stats import skewnorm

        a = float((distribution or {}).get("skew", -4.0))
        x = skewnorm.rvs(a, size=size, random_state=rng)
        return loc + (x - skewnorm.mean(a)) / skewnorm.std(a) * scale
    if family == "student_t":
        from scipy.stats import t

        df = float((distribution or {}).get("df", 4.0))
        if df <= 2:
            raise ValueError("student_t needs df > 2 for a finite variance")
        x = t.rvs(df, size=size, random_state=rng)
        return loc + x * math.sqrt((df - 2.0) / df) * scale
    raise ValueError(f"unknown difference distribution {family!r}")


def bootstrap_lcb_vectorized(
    category_diffs: Mapping[str, np.ndarray],
    *,
    n_resamples: int,
    rng: np.random.Generator,
    alpha: float = 0.05,
) -> float:
    """Planning bootstrap, batched per category.

    Distributionally identical to :func:`bootstrap_lcb_for_dataset` (same
    within-category resampling, same two-stage mean, same 5th percentile) but
    draws all replicates for one category in a single call. It is a planning
    accelerator only: the confirmatory S-09 evaluator keeps the frozen
    per-replicate, per-category draw order. Its LCB is not a gate value.
    """
    evaluable = sorted(category_diffs)
    per_category_means = []
    for category in evaluable:
        d = category_diffs[category]
        n = d.size
        idx = rng.integers(0, n, size=(n_resamples, n))
        per_category_means.append(d[idx].mean(axis=1))
    reps = np.mean(np.stack(per_category_means, axis=0), axis=0)
    return float(np.percentile(reps, 100.0 * alpha))


def normal_approximation_power(
    *,
    n_per_category: Mapping[str, int],
    delta_true: float,
    sigma: float | Sequence[float] | Mapping[str, float],
    margin: float = 0.10,
    alpha: float = 0.05,
    per_category_sigma: Mapping[str, float] | None = None,
) -> tuple[float, float]:
    """The unequal-n normal approximation, returned as ``(power, se)``.

    ``SE = (1/k) * sqrt(sum_i sigma_i^2 / n_i)`` with design effect fixed at 1.0.
    Kept as a comparator for the simulated bootstrap power, never as the gate.
    """
    categories = sorted(n_per_category)
    k = len(categories)
    if per_category_sigma is None:
        if isinstance(sigma, Mapping):
            per_category_sigma = {c: float(sigma[c]) for c in categories}
        elif isinstance(sigma, (list, tuple)):
            per_category_sigma = {c: float(sigma[i]) for i, c in enumerate(categories)}
        else:
            per_category_sigma = {c: float(sigma) for c in categories}
    var_term = sum(per_category_sigma[c] ** 2 / int(n_per_category[c]) for c in categories)
    se = math.sqrt(var_term) / k
    z_alpha = NormalDist().inv_cdf(1.0 - alpha)
    return float(NormalDist().cdf((delta_true - margin) / se - z_alpha)), se


def simulate_gate(
    *,
    n_per_category: Mapping[str, int],
    delta_true: float,
    sigma: float | Sequence[float] | Mapping[str, float],
    n_datasets: int = 1000,
    n_resamples: int = 500,
    seed: int = 0,
    margin: float = 0.10,
    alpha: float = 0.05,
    per_category_delta: Mapping[str, float] | None = None,
    per_category_sigma: Mapping[str, float] | None = None,
    difference_distribution: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Monte Carlo rejection rate of the actual bootstrap gate.

    At ``delta_true == margin`` the rejection rate *is* the type-I error rate at
    the boundary; above the margin it is power. Both are reported with Wilson
    intervals so a high outer repetition count yields a precise estimate.
    """
    categories = sorted(n_per_category)
    n_map = {c: int(n_per_category[c]) for c in categories}
    for c in categories:
        if n_map[c] < 1:
            raise ValueError(f"n_per_category[{c!r}] must be >= 1")
    if per_category_delta is None:
        per_category_delta = {c: float(delta_true) for c in categories}
    if per_category_sigma is None:
        if isinstance(sigma, Mapping):
            per_category_sigma = {c: float(sigma[c]) for c in categories}
        elif isinstance(sigma, (list, tuple)):
            per_category_sigma = {c: float(sigma[i]) for i, c in enumerate(categories)}
        else:
            per_category_sigma = {c: float(sigma) for c in categories}

    rng = np.random.default_rng(seed)
    passes = 0
    lcbs: list[float] = []
    for _ in range(n_datasets):
        cat_diffs = {
            c: _draw_differences(
                rng,
                loc=float(per_category_delta[c]),
                scale=float(per_category_sigma[c]),
                size=n_map[c],
                distribution=difference_distribution,
            )
            for c in categories
        }
        lcb = bootstrap_lcb_vectorized(cat_diffs, n_resamples=n_resamples, rng=rng, alpha=alpha)
        lcbs.append(lcb)
        if lcb > margin:
            passes += 1

    power = passes / n_datasets
    ci_lo, ci_hi = _wilson_ci(passes, n_datasets)
    normal_power, se = normal_approximation_power(
        n_per_category=n_map,
        delta_true=float(delta_true),
        sigma=sigma,
        margin=margin,
        alpha=alpha,
        per_category_sigma=per_category_sigma,
    )
    return {
        "delta_true": float(delta_true),
        "margin": float(margin),
        "n_per_category": n_map,
        "n_total": sum(n_map.values()),
        "per_category_sigma": {c: float(per_category_sigma[c]) for c in categories},
        "difference_distribution": dict(difference_distribution or {"family": "normal"}),
        "n_datasets": n_datasets,
        "n_resamples": n_resamples,
        "seed": seed,
        "passes": passes,
        "rejection_rate": power,
        "rejection_rate_ci_low": ci_lo,
        "rejection_rate_ci_high": ci_hi,
        "normal_approx_power": normal_power,
        "normal_approx_se": se,
        "simulated_minus_normal": power - normal_power,
        "lcb_mean": float(np.mean(lcbs)),
        "lcb_sd": float(np.std(lcbs, ddof=1)),
    }


def simulate_lcb_reliability(
    *,
    n_values: Sequence[int] = (3, 4),
    n_categories: int = 10,
    delta_true: float = 0.20,
    sigma: float = 0.30,
    n_datasets: int = 1000,
    n_resamples: int = 500,
    seed: int = 0,
    alpha: float = 0.05,
    difference_distribution: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Is the S-09 lower bound trustworthy at the smallest defensible category n?

    Reports the empirical coverage of the one-sided 95% LCB for the true
    category-balanced mean, the fraction of datasets with a degenerate bootstrap
    distribution, and the median number of distinct replicate values. Nominal
    coverage is 0.95; a category with n = 1 cannot estimate uncertainty at all.
    """
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    for n in n_values:
        if n < 1:
            raise ValueError("n must be >= 1")
        n_map = {f"c{i}": n for i in range(n_categories)}
        lcbs: list[float] = []
        covered = 0
        zero_variance = 0
        distinct_counts: list[int] = []
        for _ in range(n_datasets):
            cat_diffs = {
                c: _draw_differences(
                    rng, loc=delta_true, scale=sigma, size=n,
                    distribution=difference_distribution,
                )
                for c in n_map
            }
            lcb = bootstrap_lcb_vectorized(cat_diffs, n_resamples=n_resamples, rng=rng, alpha=alpha)
            lcbs.append(lcb)
            if lcb <= delta_true:
                covered += 1
            # Degeneracy check: recompute one dataset's replicate support.
            idx = np.stack(
                [rng.integers(0, n, size=(n_resamples, n)) for _ in n_map], axis=0
            )
            means = np.stack(
                [cat_diffs[c][idx[i]].mean(axis=1) for i, c in enumerate(n_map)], axis=0
            )
            reps = means.mean(axis=0)
            if len(np.unique(np.round(reps, 12))) == 1:
                zero_variance += 1
            distinct_counts.append(len(np.unique(np.round(reps, 12))))
        out.append(
            {
                "n_per_category": n,
                "n_categories": n_categories,
                "n_datasets": n_datasets,
                "n_resamples": n_resamples,
                "delta_true": delta_true,
                "sigma": sigma,
                "difference_distribution": dict(difference_distribution or {"family": "normal"}),
                "nominal_lcb_coverage": 1.0 - alpha,
                "empirical_lcb_coverage": covered / n_datasets,
                "coverage_ci_low": _wilson_ci(covered, n_datasets)[0],
                "coverage_ci_high": _wilson_ci(covered, n_datasets)[1],
                "fraction_zero_variance": zero_variance / n_datasets,
                "median_distinct_replicates": float(np.median(distinct_counts)),
                "min_distinct_replicates": int(np.min(distinct_counts)),
                "median_lcb": float(np.median(lcbs)),
            }
        )
    return out


def simulate_lcb_coverage(
    *,
    n_per_category: Mapping[str, int],
    delta_true: float = 0.20,
    sigma: float | Mapping[str, float] = 0.30,
    n_datasets: int = 1000,
    n_resamples: int = 500,
    seed: int = 0,
    alpha: float = 0.05,
    difference_distribution: Mapping[str, Any] | None = None,
    per_category_sigma: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """LCB coverage for an arbitrary unequal per-category allocation.

    The true category-balanced estimand is ``mean_i delta_i``; with a common
    ``delta_true`` it is that value. Coverage is the fraction of datasets whose
    one-sided 95% LCB is at or below it. Nominal coverage is ``1 - alpha``.
    """
    categories = sorted(n_per_category)
    n_map = {c: int(n_per_category[c]) for c in categories}
    if per_category_sigma is None:
        if isinstance(sigma, Mapping):
            per_category_sigma = {c: float(sigma[c]) for c in categories}
        else:
            per_category_sigma = {c: float(sigma) for c in categories}
    rng = np.random.default_rng(seed)
    covered = 0
    lcbs: list[float] = []
    for _ in range(n_datasets):
        cat_diffs = {
            c: _draw_differences(
                rng,
                loc=float(delta_true),
                scale=float(per_category_sigma[c]),
                size=n_map[c],
                distribution=difference_distribution,
            )
            for c in categories
        }
        lcb = bootstrap_lcb_vectorized(
            cat_diffs, n_resamples=n_resamples, rng=rng, alpha=alpha
        )
        lcbs.append(lcb)
        if lcb <= delta_true:
            covered += 1
    lo, hi = _wilson_ci(covered, n_datasets)
    return {
        "n_per_category": n_map,
        "n_total": sum(n_map.values()),
        "delta_true": float(delta_true),
        "sigma": (
            float(sigma) if not isinstance(sigma, Mapping) else dict(per_category_sigma)
        ),
        "difference_distribution": dict(difference_distribution or {"family": "normal"}),
        "n_datasets": n_datasets,
        "n_resamples": n_resamples,
        "nominal_lcb_coverage": 1.0 - alpha,
        "empirical_lcb_coverage": covered / n_datasets,
        "coverage_ci_low": lo,
        "coverage_ci_high": hi,
        "median_lcb": float(np.median(lcbs)),
    }


def simulate_category_minimums(
    *,
    n_values: Sequence[int] = (1, 2, 3, 4, 5, 6, 8, 10),
    n_categories: int = 10,
    delta_true: float = 0.20,
    sigma: float = 0.30,
    n_datasets: int = 200,
    n_resamples: int = 200,
    seed: int = 0,
    margin: float = 0.10,
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """How small can a per-category n be before the bootstrap cannot estimate uncertainty?

    For each candidate n, every category has exactly n sequences. Reports the median
    number of distinct bootstrap replicate values (a proxy for support size), the
    fraction of datasets in which the bootstrap variance is zero, the median LCB,
    and the fraction of datasets whose LCB exceeds the margin. A category with n=1
    yields a single replicate value and zero variance, i.e. no uncertainty
    estimate at all.
    """
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    for n in n_values:
        if n < 1:
            raise ValueError("n must be >= 1")
        n_map = {f"c{i}": n for i in range(n_categories)}
        passes = 0
        distinct_counts: list[int] = []
        zero_var = 0
        lcbs: list[float] = []
        for _ in range(n_datasets):
            cat_diffs = {
                c: rng.normal(loc=delta_true, scale=sigma, size=n) for c in n_map
            }
            # replicate distribution for this dataset
            evaluable = sorted(cat_diffs)
            reps = np.empty(n_resamples, dtype=float)
            for r in range(n_resamples):
                total = 0.0
                for c in evaluable:
                    d = cat_diffs[c]
                    idx = rng.integers(0, n, size=n)
                    total += float(d[idx].mean())
                reps[r] = total / len(evaluable)
            distinct = len(np.unique(np.round(reps, 9)))
            distinct_counts.append(distinct)
            var = float(np.var(reps, ddof=1)) if n_resamples > 1 else 0.0
            if distinct == 1:
                zero_var += 1
            lcb = float(np.percentile(reps, 100.0 * alpha))
            lcbs.append(lcb)
            if lcb > margin:
                passes += 1
        out.append(
            {
                "n_per_category": n,
                "n_categories": n_categories,
                "n_datasets": n_datasets,
                "n_resamples": n_resamples,
                "delta_true": delta_true,
                "sigma": sigma,
                "median_distinct_replicates": float(np.median(distinct_counts)),
                "min_distinct_replicates": int(np.min(distinct_counts)),
                "fraction_zero_variance": zero_var / n_datasets,
                "median_lcb": float(np.median(lcbs)),
                "power": passes / n_datasets,
            }
        )
    return out
