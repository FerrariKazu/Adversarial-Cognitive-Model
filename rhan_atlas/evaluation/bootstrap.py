"""Paired sequence-level bootstrap uncertainty for G5-v2.

The sampling unit is the sequence, never the frame. Two procedures live here and
they estimate different quantities:

``paired_sequence_bootstrap``
    Resamples the pooled sequence list and returns a two-sided percentile
    interval for ``mean(values_a) - mean(values_b)``. This is the estimator used
    for the S-08 Brier criterion and for diagnostics. It reproduces the
    *sequence-population* mean difference, which under unequal per-category
    sequence counts is **not** the S-02 primary estimand. It must not be used for
    the S-09 AP50 gate.

``category_balanced_paired_bootstrap``
    The approved S-02/S-09 procedure: resample sequences independently *within
    each category*, keep the observed number of resampled sequences per
    category, apply the same resampled indices to both arms (pairing), recompute
    the two-stage category-balanced difference in every replicate, and report the
    one-sided 95% lower bound as the 5th percentile of the replicate
    distribution (Rule A).

Owner-fixed settings (``G5_OWNER_DECISION_RECORD_2026-11-28.md`` §9, amended 2026-12-05):
10,000+ resamples, percentile method, fixed recorded seed, confidence level 0.95,
one-sided, lower bound = 5th percentile, same sequences and pairing in both
arms. Settings the owner record leaves unnamed (PRNG algorithm and draw order,
quantile interpolation) are named explicitly in the returned record so they can
be frozen before a run; see ``PRNG_CONVENTION`` and ``QUANTILE_CONVENTION``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from rhan_atlas.evaluation.detection import EmptyGroundTruthError

#: S-02 estimand name, serialized with every S-09 result.
CATEGORY_BALANCED_ESTIMAND = "category_balanced_sequence_ap50"

#: S-09 owner-fixed interval settings.
DEFAULT_RESAMPLES = 10000
DEFAULT_ALPHA = 0.05

#: Conventions not named by the owner decision record, recorded so a freeze is
#: explicit rather than implied. Changing either is a protocol deviation.
PRNG_CONVENTION = (
    "numpy.random.default_rng(seed) (PCG64); one integers(0, n_c, size=n_c) "
    "draw per category per replicate, categories in sorted order"
)
QUANTILE_CONVENTION = "numpy.percentile default linear interpolation"


@dataclass(frozen=True)
class CategoryBalancedBootstrapResult:
    """Replicate distribution and bounds for the S-02 category-balanced ΔAP50."""

    point: float
    lower: float
    upper: float
    n_resamples: int
    seed: int
    alpha: float
    estimand: str = CATEGORY_BALANCED_ESTIMAND
    category_order: tuple[str, ...] = ()
    category_counts: dict[str, int] = field(default_factory=dict)
    per_category_point: dict[str, float] = field(default_factory=dict)
    excluded_categories: tuple[str, ...] = ()
    diffs: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)

    @property
    def confidence_level(self) -> float:
        return 1.0 - self.alpha

    @property
    def bound_quantile(self) -> float:
        """Percentile of the replicate distribution used as the lower bound."""
        return 100.0 * self.alpha

    def to_dict(self) -> dict[str, Any]:
        """Serializable S-09 record (replicate draws are not embedded)."""
        return {
            "estimand": self.estimand,
            "point": float(self.point),
            "lower": float(self.lower),
            "upper": float(self.upper),
            "confidence_level": float(self.confidence_level),
            "alpha": float(self.alpha),
            "sidedness": "one_sided",
            "interval_method": "percentile",
            "bound_quantile": float(self.bound_quantile),
            "n_resamples": int(self.n_resamples),
            "seed": int(self.seed),
            "category_order": list(self.category_order),
            "category_counts": dict(self.category_counts),
            "per_category_point": dict(self.per_category_point),
            "excluded_categories": list(self.excluded_categories),
            "prng_convention": PRNG_CONVENTION,
            "quantile_convention": QUANTILE_CONVENTION,
        }


def paired_sequence_bootstrap(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Two-sided paired bootstrap for mean(values_a) - mean(values_b).

    values_a / values_b are per-sequence scalars aligned by sequence. Resampling
    is over the pooled sequence list. This is the sequence-population estimator,
    used by the S-08 Brier criterion and by diagnostics; it is **not** the S-02
    category-balanced AP50 estimand. Use
    :func:`category_balanced_paired_bootstrap` for the S-09 gate.
    """
    a = np.asarray(values_a, dtype=float).ravel()
    b = np.asarray(values_b, dtype=float).ravel()
    if a.shape != b.shape or a.size == 0:
        raise ValueError("values_a and values_b must be non-empty and aligned")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0,1)")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("values must be finite")
    n = a.size
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=float)
    for r in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diffs[r] = float(np.mean(a[idx]) - np.mean(b[idx]))
    point = float(np.mean(a) - np.mean(b))
    lower = float(np.percentile(diffs, 100.0 * (alpha / 2.0)))
    upper = float(np.percentile(diffs, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "point": point,
        "lower": lower,
        "upper": upper,
        "n_sequences": n,
        "n_resamples": n_resamples,
        "alpha": alpha,
        "diffs": diffs,
    }


def _normalize_pairs(
    per_sequence_candidate: Mapping[str, float],
    per_sequence_comparator: Mapping[str, float],
) -> dict[str, tuple[float, float]]:
    if not per_sequence_candidate or not per_sequence_comparator:
        raise ValueError("the paired AP50 populations must be non-empty")
    candidate = {str(k): float(v) for k, v in per_sequence_candidate.items()}
    comparator = {str(k): float(v) for k, v in per_sequence_comparator.items()}
    if len(candidate) != len(per_sequence_candidate) or len(comparator) != len(
        per_sequence_comparator
    ):
        raise ValueError("sequence identifiers must be unique after string conversion")
    if set(candidate) != set(comparator):
        missing = sorted(set(candidate) - set(comparator))
        extra = sorted(set(comparator) - set(candidate))
        raise ValueError(
            "candidate and comparator must be evaluated on identical sequence "
            f"populations; missing from comparator={missing}, extra={extra}"
        )
    for name, values in (("candidate", candidate), ("comparator", comparator)):
        bad = sorted(key for key, value in values.items() if not np.isfinite(value))
        if bad:
            raise ValueError(f"{name} AP50 values must be finite; got {bad}")
    return {key: (candidate[key], comparator[key]) for key in candidate}


def category_balanced_paired_bootstrap(
    per_sequence_candidate: Mapping[str, float],
    per_sequence_comparator: Mapping[str, float],
    sequence_categories: Mapping[str, str],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    alpha: float = DEFAULT_ALPHA,
    required_categories: Sequence[str] | None = None,
    confirmatory: bool = False,
) -> CategoryBalancedBootstrapResult:
    """S-02/S-09 category-stratified paired bootstrap of ΔAP50.

    Estimand, for the fixed category set :math:`C` and the evaluated sequences
    :math:`S_c` of category :math:`c`:

    .. math::

        \\Delta = \\frac{1}{|C|} \\sum_{c \\in C} \\left(
            \\frac{1}{|S_c|} \\sum_{s \\in S_c} AP50^{cand}_s
          - \\frac{1}{|S_c|} \\sum_{s \\in S_c} AP50^{comp}_s \\right)

    In replicate :math:`r`, for every category independently draw
    :math:`|S_c|` sequence indices with replacement, apply the same indices to
    both arms, recompute the within-category means, and average the category
    differences with equal weight. The category composition is therefore fixed
    by the evaluated population, and a large category cannot absorb a small one.

    ``sequence_categories`` is the authoritative manifest assignment. It must
    cover exactly the evaluated sequences: a sequence in the category map with no
    AP50 value (for example an entirely GT-free sequence) raises rather than
    silently changing the category composition. With ``required_categories`` the
    fixed preregistered category set is named; categories in it with no evaluated
    sequence are excluded from the macro and reported by name (S-02), never
    averaged in as zero.

    ``lower`` is the one-sided 95% lower confidence bound: the 5th percentile of
    the replicate distribution (S-09). ``upper`` is the 95th percentile and is
    reported as a diagnostic only; the gate uses ``lower``.

    ``confirmatory=True`` enforces the owner-fixed settings: exactly 10,000
    resamples and ``alpha == 0.05``. A development run may use fewer resamples.
    """
    pairs = _normalize_pairs(per_sequence_candidate, per_sequence_comparator)
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0,1)")
    if confirmatory and n_resamples != DEFAULT_RESAMPLES:
        raise ValueError(
            f"S-09 fixes {DEFAULT_RESAMPLES} resamples; got {n_resamples}"
        )
    if confirmatory and not np.isclose(alpha, DEFAULT_ALPHA):
        raise ValueError(f"S-09 fixes alpha={DEFAULT_ALPHA}; got {alpha}")

    assignment: dict[str, str] = {}
    for key, value in sequence_categories.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(
                f"sequence_categories keys must be non-empty strings, got {key!r}"
            )
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"sequence_categories values must be non-empty strings, got {value!r}"
            )
        assignment[key] = value
    if len(assignment) != len(sequence_categories):
        raise ValueError("sequence identifiers must be unique after string conversion")
    evaluated = set(pairs)
    unmapped = sorted(evaluated - set(assignment))
    if unmapped:
        raise ValueError(
            "evaluated sequences are missing from the authoritative category "
            f"assignment: {unmapped}"
        )
    unscored = sorted(set(assignment) - evaluated)
    if unscored:
        raise ValueError(
            "the category assignment names sequences with no AP50 value: "
            f"{unscored}; GT-free or failed sequences must be excluded and "
            "reported before the bootstrap, never silently dropped"
        )

    required: tuple[str, ...]
    if required_categories is not None:
        required = tuple(str(c) for c in required_categories)
        if len(set(required)) != len(required):
            raise ValueError("required_categories must not contain duplicates")
        unknown = sorted(set(assignment.values()) - set(required))
        if unknown:
            raise ValueError(
                f"evaluated sequences carry categories outside the fixed set: {unknown}"
            )
        declared = set(required)
    else:
        required = ()
        declared = set(assignment.values())

    sequence_ids_by_category: dict[str, list[str]] = {category: [] for category in declared}
    for sequence_id, category in assignment.items():
        sequence_ids_by_category[category].append(sequence_id)
    for category in sequence_ids_by_category:
        sequence_ids_by_category[category].sort()

    evaluable = [category for category in sorted(declared) if sequence_ids_by_category[category]]
    excluded = tuple(
        category for category in sorted(declared) if not sequence_ids_by_category[category]
    )
    if confirmatory and excluded:
        raise EmptyGroundTruthError(
            "confirmatory bootstrap is missing preregistered categories "
            f"{list(excluded)}; a missing category is an integrity failure, "
            "not a diagnostic exclusion (S-02)"
        )
    if not evaluable:
        raise ValueError(
            "no category in the fixed set has an evaluated sequence; an empty "
            "population is an error, never a pass (S-03)"
        )

    per_category_point: dict[str, float] = {}
    arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for category in evaluable:
        sequence_ids = sequence_ids_by_category[category]
        candidate_values = np.array([pairs[s][0] for s in sequence_ids], dtype=float)
        comparator_values = np.array([pairs[s][1] for s in sequence_ids], dtype=float)
        arrays[category] = (candidate_values, comparator_values)
        per_category_point[category] = float(
            candidate_values.mean() - comparator_values.mean()
        )

    point = float(np.mean(list(per_category_point.values())))
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=float)
    n_categories = len(evaluable)
    for r in range(n_resamples):
        total = 0.0
        for category in evaluable:
            candidate_values, comparator_values = arrays[category]
            size = candidate_values.size
            idx = rng.integers(0, size, size=size)
            total += float(candidate_values[idx].mean() - comparator_values[idx].mean())
        diffs[r] = total / n_categories

    lower = float(np.percentile(diffs, 100.0 * alpha))
    upper = float(np.percentile(diffs, 100.0 * (1.0 - alpha)))
    return CategoryBalancedBootstrapResult(
        point=point,
        lower=lower,
        upper=upper,
        n_resamples=n_resamples,
        seed=int(seed),
        alpha=float(alpha),
        category_order=tuple(evaluable),
        category_counts={
            category: len(sequence_ids_by_category[category]) for category in evaluable
        },
        per_category_point=per_category_point,
        excluded_categories=excluded,
        diffs=diffs,
    )
