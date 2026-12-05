"""AP50 aggregations for G5-v2.

The owner decision record of 2026-11-28 approves
``category_balanced_sequence_ap50`` as the primary estimand: one AP50 per
sequence, an unweighted mean within each preregistered category, then an
unweighted mean over categories. The other three aggregations remain available
as labelled diagnostics only and are never substituted for the gate statistic.

The four conventions answer different questions:

``pooled_ap50``
    One precision/recall curve over every prediction and ground-truth box in the
    population, ranked globally. Answers: "over all boxes, how well does the
    ranked list retrieve them?" Long sequences and high-scoring categories
    dominate, and a prediction's rank can be decided by a different sequence's
    score calibration.

``frame_macro_ap50``
    AP50 per frame, then an unweighted mean over frames with ground truth.
    Answers: "how well does an average frame score?" Frames with one object are
    as important as frames with ten, and a frame with a single miss scores 0.

``sequence_mean_ap50``
    AP50 per sequence (frames pooled inside the sequence), then an unweighted
    mean over sequences with ground truth. Answers: "how well does an average
    video score?" Sequence length no longer sets the weight, but a sequence with
    many objects contributes the same as one with a single object, so per-object
    difficulty is still unevenly weighted inside a sequence.

``category_balanced_sequence_ap50``
    Sequence-level AP50, averaged within category over that category's
    sequences, then averaged unweighted over categories. Answers: "for a
    randomly chosen category and a randomly chosen sequence of that category,
    what AP50 should we expect?" This is the estimand a sequence-level paired
    bootstrap can describe, because every resampling unit contributes exactly
    one AP50 per category.

The primary function enforces S-03: entirely GT-free sequences are excluded from
the estimand and are an integrity failure in a confirmatory population; an empty
population raises rather than returning a passing or zero value. The diagnostic
functions also raise on an empty population.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from rhan_atlas.evaluation.ap_conventions import ap_all_point
from rhan_atlas.evaluation.bootstrap import (
    CategoryBalancedBootstrapResult,
    category_balanced_paired_bootstrap,
)
from rhan_atlas.evaluation.detection import (
    DetectionCandidate,
    EmptyEvaluationPopulationError,
    EmptyGroundTruthError,
    GroundTruth,
    OutputContractError,
    ap50 as sequence_ap50_primitive,
)

AGGREGATIONS: tuple[str, ...] = (
    "pooled_ap50",
    "frame_macro_ap50",
    "sequence_mean_ap50",
    "category_balanced_sequence_ap50",
)

ESTIMANDS: dict[str, str] = {
    "pooled_ap50": (
        "Ranking quality over the pooled box population; each box is weighted "
        "equally and ranks are global across sequences. Diagnostic only."
    ),
    "frame_macro_ap50": (
        "Mean per-frame AP50 over frames with ground truth; frames are weighted "
        "equally regardless of object count or sequence length. Diagnostic only."
    ),
    "sequence_mean_ap50": (
        "Mean per-sequence AP50 over sequences with ground truth; videos are "
        "weighted equally and objects within a video are weighted by that "
        "video's own ranking. Diagnostic only."
    ),
    "category_balanced_sequence_ap50": (
        "Expected AP50 for a uniformly chosen category and a uniformly chosen "
        "sequence of that category. Primary estimand: categories and sequences "
        "are both weighted equally, and every sequence contributes one value "
        "per category to a paired bootstrap."
    ),
}

TIE_MODE = "group"


def _frames_with_ground_truth(ground_truths: Sequence[GroundTruth]) -> list[tuple[str, str | None]]:
    seen: list[tuple[str, str | None]] = []
    for gt in ground_truths:
        key = (gt.sequence_id, gt.frame_id)
        if key not in seen:
            seen.append(key)
    return seen


def _subset(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    sequence_id: str | None = None,
    frame_id: str | None = None,
    category: Any = None,
) -> tuple[list[DetectionCandidate], list[GroundTruth]]:
    preds = [
        p
        for p in predictions
        if (sequence_id is None or p.sequence_id == sequence_id)
        and (frame_id is None or p.frame_id == frame_id)
        and (category is None or p.category == category)
    ]
    gts = [
        g
        for g in ground_truths
        if (sequence_id is None or g.sequence_id == sequence_id)
        and (frame_id is None or g.frame_id == frame_id)
        and (category is None or g.category == category)
    ]
    return preds, gts


def _require_nonempty_ground_truth(ground_truths: Sequence[GroundTruth]) -> None:
    if not ground_truths:
        raise EmptyEvaluationPopulationError(
            "an evaluation population with no ground truth is an error, not AP=0 "
            "and not a pass (S-03)"
        )


def pooled_ap50(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float = 0.50,
) -> float:
    """Diagnostic: one global PR curve over every box (micro-averaging)."""
    _require_nonempty_ground_truth(ground_truths)
    return ap_all_point(
        predictions,
        ground_truths,
        iou_threshold=iou_threshold,
        class_aware=True,
        category=None,
        tie_mode=TIE_MODE,
    )


def frame_macro_ap50(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float = 0.50,
) -> float:
    """Diagnostic: unweighted mean of per-frame AP50 over frames with ground truth."""
    _require_nonempty_ground_truth(ground_truths)
    frames = _frames_with_ground_truth(ground_truths)
    values = []
    for sequence_id, frame_id in frames:
        preds, gts = _subset(
            predictions, ground_truths, sequence_id=sequence_id, frame_id=frame_id
        )
        values.append(ap_all_point(preds, gts, iou_threshold=iou_threshold, tie_mode=TIE_MODE))
    return float(np.mean(values))


def sequence_mean_ap50(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float = 0.50,
) -> float:
    """Diagnostic: unweighted mean of per-sequence AP50 over sequences with GT."""
    _require_nonempty_ground_truth(ground_truths)
    sequence_ids = list(dict.fromkeys(g.sequence_id for g in ground_truths))
    values = []
    for sequence_id in sequence_ids:
        preds, gts = _subset(predictions, ground_truths, sequence_id=sequence_id)
        values.append(ap_all_point(preds, gts, iou_threshold=iou_threshold, tie_mode=TIE_MODE))
    return float(np.mean(values))


@dataclass(frozen=True)
class CategoryBalancedReport:
    """Primary estimand plus the exclusions that produced it."""

    value: float
    per_category: dict[str, float] = field(default_factory=dict)
    per_sequence: dict[str, float] = field(default_factory=dict)
    excluded_gt_free_sequences: tuple[str, ...] = ()
    excluded_categories: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimand": "category_balanced_sequence_ap50",
            "value": float(self.value),
            "per_category": dict(self.per_category),
            "per_sequence": dict(self.per_sequence),
            "excluded_gt_free_sequences": list(self.excluded_gt_free_sequences),
            "excluded_categories": list(self.excluded_categories),
        }


def category_balanced_sequence_ap50_report(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float = 0.50,
    sequence_categories: Mapping[str, str] | None = None,
    confirmatory: bool = False,
) -> CategoryBalancedReport:
    """Compute the approved primary estimand with explicit exclusions.

    ``sequence_categories`` is the authoritative sequence-to-category assignment
    from the evaluation manifest. When supplied, it fixes the category set and
    sequence population before AP values are seen; a ground-truth category that
    disagrees with it is an error. When omitted, categories are derived from the
    ground truth (development diagnostics only).

    An entirely GT-free sequence is excluded and reported. With
    ``confirmatory=True`` its presence raises instead, because the confirmatory
    population must contain zero such sequences (S-03).
    """
    if not ground_truths and sequence_categories is None:
        raise EmptyEvaluationPopulationError(
            "an empty evaluated population is an error, never AP=0 and never a pass (S-03)"
        )

    gt_categories: dict[str, set[str]] = {}
    for gt in ground_truths:
        gt_categories.setdefault(str(gt.sequence_id), set()).add(str(gt.category))

    if sequence_categories is not None:
        mapping: dict[str, str] = {}
        for key, value in sequence_categories.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(
                    f"sequence_categories keys must be non-empty strings, got {key!r}"
                )
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"sequence_categories values must be non-empty strings, got {value!r}"
                )
            mapping[key] = value
        unknown = sorted(set(gt_categories) - set(mapping))
        if unknown:
            raise ValueError(
                "ground-truth sequences are missing from the evaluation manifest: "
                f"{unknown}"
            )
        for sequence_id, categories in gt_categories.items():
            expected = mapping[sequence_id]
            if categories != {expected}:
                raise ValueError(
                    f"sequence {sequence_id!r} has ground-truth categories {sorted(categories)} "
                    f"but the manifest assigns {expected!r}"
                )
        categories = sorted(set(mapping.values()), key=str)
        sequence_ids_by_category = {
            category: sorted(
                (sequence_id for sequence_id, value in mapping.items() if value == category),
                key=str,
            )
            for category in categories
        }
    else:
        categories = sorted({str(c) for c in {g.category for g in ground_truths}}, key=str)
        sequence_ids_by_category = {
            category: sorted(
                {
                    str(g.sequence_id)
                    for g in ground_truths
                    if str(g.category) == category
                },
                key=str,
            )
            for category in categories
        }

    if not categories:
        raise EmptyGroundTruthError(
            "no category in the evaluated population has ground truth (S-03)"
        )

    per_category: dict[str, float] = {}
    per_sequence: dict[str, float] = {}
    excluded_gt_free: list[str] = []
    excluded_categories: list[str] = []
    for category in categories:
        values: list[float] = []
        for sequence_id in sequence_ids_by_category[category]:
            preds = [p for p in predictions if str(p.sequence_id) == sequence_id]
            gts = [
                g
                for g in ground_truths
                if str(g.sequence_id) == sequence_id and str(g.category) == category
            ]
            if not gts:
                excluded_gt_free.append(sequence_id)
                if confirmatory:
                    raise EmptyGroundTruthError(
                        f"confirmatory population contains entirely GT-free sequence "  # noqa: E501
                        f"{sequence_id!r} (S-03); zero are permitted"
                    )
                continue
            value = sequence_ap50_primitive(
                preds,
                gts,
                iou_threshold=iou_threshold,
                class_aware=True,
            )
            values.append(value)
            per_sequence[f"{sequence_id}/{category}"] = float(value)
        if values:
            per_category[category] = float(np.mean(values))
        else:
            excluded_categories.append(category)

    if not per_category:
        raise EmptyGroundTruthError(
            "the evaluated population contains no sequence AP value (S-03)"
        )
    if confirmatory and excluded_categories:
        raise EmptyGroundTruthError(
            "confirmatory AP evaluation is missing categories "
            f"{list(excluded_categories)}; a missing category is an integrity "
            "failure, not a diagnostic exclusion (S-02)"
        )
    return CategoryBalancedReport(
        value=float(np.mean(list(per_category.values()))),
        per_category=per_category,
        per_sequence=per_sequence,
        excluded_gt_free_sequences=tuple(sorted(set(excluded_gt_free))),
        excluded_categories=tuple(sorted(set(excluded_categories))),
    )


def category_balanced_sequence_ap50(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float = 0.50,
    sequence_categories: Mapping[str, str] | None = None,
    confirmatory: bool = False,
) -> float:
    """Approved primary estimand: category-balanced mean of per-sequence AP50."""
    return category_balanced_sequence_ap50_report(
        predictions,
        ground_truths,
        iou_threshold=iou_threshold,
        sequence_categories=sequence_categories,
        confirmatory=confirmatory,
    ).value


@dataclass(frozen=True)
class AggregationValue:
    name: str
    value: float
    estimand: str


def _arm_sequence_values(
    report: CategoryBalancedReport,
    assignment: Mapping[str, str],
) -> dict[str, float]:
    """Per-sequence AP50 keyed by sequence id, restricted to scored sequences."""
    values: dict[str, float] = {}
    for sequence_id, category in assignment.items():
        key = f"{sequence_id}/{category}"
        if key in report.per_sequence:
            values[str(sequence_id)] = float(report.per_sequence[key])
    return values


@dataclass(frozen=True)
class CategoryBalancedPairedReport:
    """Candidate and comparator on the S-02 estimand with a verified pairing.

    ``per_sequence`` maps each evaluated sequence to its paired
    ``(candidate AP50, comparator AP50)``. The two AP50 values are computed from
    the same frame population and are resampled together by
    :meth:`bootstrap`, so the pairing cannot drift between arms.
    """

    candidate: CategoryBalancedReport
    comparator: CategoryBalancedReport
    sequence_categories: dict[str, str]
    per_sequence: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def delta(self) -> float:
        return float(self.candidate.value - self.comparator.value)

    def bootstrap(
        self,
        *,
        n_resamples: int = 1000,
        seed: int = 0,
        alpha: float = 0.05,
        confirmatory: bool = False,
    ) -> CategoryBalancedBootstrapResult:
        """S-09 category-stratified paired bootstrap of this pairing."""
        fixed_categories = tuple(self.candidate.per_category) + tuple(
            category
            for category in self.candidate.excluded_categories
            if category not in self.candidate.per_category
        )
        return category_balanced_paired_bootstrap(
            {key: pair[0] for key, pair in self.per_sequence.items()},
            {key: pair[1] for key, pair in self.per_sequence.items()},
            {key: self.sequence_categories[key] for key in self.per_sequence},
            n_resamples=n_resamples,
            seed=seed,
            alpha=alpha,
            required_categories=fixed_categories or None,
            confirmatory=confirmatory,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimand": "category_balanced_sequence_ap50",
            "candidate": self.candidate.to_dict(),
            "comparator": self.comparator.to_dict(),
            "delta": self.delta,
            "per_sequence": {
                key: {"candidate": pair[0], "comparator": pair[1]}
                for key, pair in self.per_sequence.items()
            },
        }


def category_balanced_sequence_ap50_paired_report(
    candidate_predictions: Sequence[DetectionCandidate],
    comparator_predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float = 0.50,
    sequence_categories: Mapping[str, str] | None = None,
    confirmatory: bool = False,
) -> CategoryBalancedPairedReport:
    """Both arms on the authoritative category assignment and one GT population.

    The comparator is evaluated on the same ground truth as the candidate (one
    shared ``ground_truths`` argument, so a different GT population cannot be
    compared by accident). After computing both reports this function requires
    identical scored-sequence sets, identical category sets and identical
    exclusion sets; a mismatch raises instead of producing a paired statistic
    over different populations (S-02/S-09 pairing prerequisite).
    """
    if sequence_categories is None:
        raise ValueError(
            "the primary category-balanced estimand requires the authoritative "
            "sequence-to-category assignment (S-02); categories cannot be derived "
            "from ground truth for a gate statistic"
        )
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
    candidate = category_balanced_sequence_ap50_report(
        candidate_predictions,
        ground_truths,
        iou_threshold=iou_threshold,
        sequence_categories=assignment,
        confirmatory=confirmatory,
    )
    comparator = category_balanced_sequence_ap50_report(
        comparator_predictions,
        ground_truths,
        iou_threshold=iou_threshold,
        sequence_categories=assignment,
        confirmatory=confirmatory,
    )
    if candidate.excluded_gt_free_sequences != comparator.excluded_gt_free_sequences:
        raise OutputContractError(
            "candidate and comparator exclude different GT-free sequences: "
            f"candidate={list(candidate.excluded_gt_free_sequences)}, "
            f"comparator={list(comparator.excluded_gt_free_sequences)}"
        )
    if candidate.excluded_categories != comparator.excluded_categories:
        raise OutputContractError(
            "candidate and comparator exclude different categories: "
            f"candidate={list(candidate.excluded_categories)}, "
            f"comparator={list(comparator.excluded_categories)}"
        )
    if set(candidate.per_category) != set(comparator.per_category):
        raise OutputContractError(
            "candidate and comparator category sets differ: "
            f"candidate={sorted(candidate.per_category)}, "
            f"comparator={sorted(comparator.per_category)}"
        )

    candidate_values = _arm_sequence_values(candidate, assignment)
    comparator_values = _arm_sequence_values(comparator, assignment)
    if set(candidate_values) != set(comparator_values):
        raise OutputContractError(
            "candidate and comparator scored different sequence populations: "
            f"candidate_only={sorted(set(candidate_values) - set(comparator_values))}, "
            f"comparator_only={sorted(set(comparator_values) - set(candidate_values))}"
        )
    if not candidate_values:
        raise EmptyEvaluationPopulationError(
            "no sequence was scored by both arms; an empty paired population is an "
            "error, never a pass (S-03)"
        )
    return CategoryBalancedPairedReport(
        candidate=candidate,
        comparator=comparator,
        sequence_categories=assignment,
        per_sequence={
            sequence_id: (candidate_values[sequence_id], comparator_values[sequence_id])
            for sequence_id in candidate_values
        },
    )


def aggregation_table(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float = 0.50,
) -> list[AggregationValue]:
    """All four aggregations side by side, in the declared order."""
    functions = {
        "pooled_ap50": pooled_ap50,
        "frame_macro_ap50": frame_macro_ap50,
        "sequence_mean_ap50": sequence_mean_ap50,
        "category_balanced_sequence_ap50": category_balanced_sequence_ap50,
    }
    return [
        AggregationValue(
            name=name,
            value=functions[name](predictions, ground_truths, iou_threshold=iou_threshold),
            estimand=ESTIMANDS[name],
        )
        for name in AGGREGATIONS
    ]


def spread(values: Sequence[AggregationValue]) -> float:
    """Largest minus smallest aggregation value; the ambiguity in the gate statistic."""
    if not values:
        return 0.0
    xs = [v.value for v in values]
    return float(max(xs) - min(xs))


def acceptance_outcomes(
    deltas: dict[str, float],
    *,
    margin: float,
) -> dict[str, bool]:
    """Apply rule A (``delta > margin``) to each aggregation's paired delta.

    Rule A is the Stage 2 recommendation: the gate passes only when the paired
    delta exceeds the margin for the *declared primary* aggregation. The other
    entries are reported to show whether the choice of aggregation can flip the
    decision at an identical margin.
    """
    return {name: bool(delta > margin) for name, delta in deltas.items()}
