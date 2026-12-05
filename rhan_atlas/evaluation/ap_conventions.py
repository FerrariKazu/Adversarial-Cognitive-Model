"""NON-NORMATIVE reference implementations of competing AP conventions.

This module exists so that the Stage 2 semantics decisions can be argued with
numbers instead of adjectives. It implements several established AP integration
and aggregation conventions side by side, plus an order-independent treatment of
tied confidence scores.

**Nothing here is normative for G5-v2.** The production evaluator is
``rhan_atlas.evaluation.detection.ap50`` / ``sequence_ap50``; this module is not
imported by it and must not be used to produce a G5 result. The owner decisions
of 2026-11-28 select all-point integration, category-balanced per-sequence
aggregation, exclusion of GT-free sequences and tied-threshold group evaluation;
the alternatives here are retained as non-normative sensitivity references.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from rhan_atlas.evaluation.detection import (
    DetectionCandidate,
    GroundTruth,
    match_detections,
)


def tied_score_groups(predictions: Sequence[DetectionCandidate]) -> list[list[int]]:
    """Group prediction indices by exactly equal confidence, highest first.

    Within a group the order is ascending index, so the grouping itself is
    invariant to the caller's ordering of predictions with distinct scores and
    only relies on index order inside an exact tie.
    """
    order = sorted(range(len(predictions)), key=lambda i: (-predictions[i].score, i))
    groups: list[list[int]] = []
    for index in order:
        if groups and predictions[groups[-1][0]].score == predictions[index].score:
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups


def _pr_points(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float,
    class_aware: bool,
    category: Any = None,
    tie_mode: str = "group",
) -> tuple[list[float], list[float], int]:
    """Precision/recall points for one category (or the pooled population).

    ``tie_mode="group"`` evaluates every exactly-tied score as one threshold, so
    the curve -- and therefore AP -- does not depend on the incidental order of
    predictions with equal confidence. ``tie_mode="index"`` reproduces the
    order-dependent convention used by the frozen evaluator (index tie-break).
    """
    preds = list(predictions)
    gts = list(ground_truths)
    if category is not None:
        preds = [p for p in preds if p.category == category]
        gts = [g for g in gts if g.category == category]
    n_gt = len(gts)
    if not preds:
        return [], [], n_gt
    if tie_mode not in {"group", "index"}:
        raise ValueError("tie_mode must be 'group' or 'index'")
    match = match_detections(preds, gts, iou_threshold=iou_threshold, class_aware=class_aware)

    tp = 0
    fp = 0
    recalls: list[float] = []
    precisions: list[float] = []
    if tie_mode == "index":
        for group in tied_score_groups(preds):
            for index in group:
                if match.pred_is_tp[index]:
                    tp += 1
                else:
                    fp += 1
                recalls.append(tp / n_gt if n_gt else 0.0)
                precisions.append(tp / (tp + fp))
        return recalls, precisions, n_gt

    for group in tied_score_groups(preds):
        group_tp = sum(1 for index in group if match.pred_is_tp[index])
        tp += group_tp
        fp += len(group) - group_tp
        recalls.append(tp / n_gt if n_gt else 0.0)
        precisions.append(tp / (tp + fp))
    return recalls, precisions, n_gt


def _envelope(recalls: Sequence[float], precisions: Sequence[float]) -> list[float]:
    env = list(precisions)
    for k in range(len(env) - 2, -1, -1):
        if env[k] < env[k + 1]:
            env[k] = env[k + 1]
    return env


def ap_all_point(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float = 0.50,
    class_aware: bool = True,
    category: Any = None,
    tie_mode: str = "group",
) -> float:
    """All-point interpolated AP (VOC 2010+): area under the envelope."""
    recalls, precisions, _ = _pr_points(
        predictions,
        ground_truths,
        iou_threshold=iou_threshold,
        class_aware=class_aware,
        category=category,
        tie_mode=tie_mode,
    )
    if not recalls:
        return 0.0
    env = _envelope(recalls, precisions)
    ap = 0.0
    previous = 0.0
    for recall, precision in zip(recalls, env):
        if recall > previous:
            ap += (recall - previous) * precision
            previous = recall
    return float(ap)


def ap_eleven_point(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float = 0.50,
    class_aware: bool = True,
    category: Any = None,
    tie_mode: str = "group",
) -> float:
    """Eleven-point interpolated AP (VOC 2007): mean over recall 0.0..1.0 step 0.1."""
    recalls, precisions, _ = _pr_points(
        predictions,
        ground_truths,
        iou_threshold=iou_threshold,
        class_aware=class_aware,
        category=category,
        tie_mode=tie_mode,
    )
    if not recalls:
        return 0.0
    env = _envelope(recalls, precisions)
    total = 0.0
    for step in range(11):
        target = step / 10.0
        best = 0.0
        for recall, precision in zip(recalls, env):
            if recall >= target:
                best = max(best, precision)
        total += best
    return float(total / 11.0)


def ap_hundred_point(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float = 0.50,
    class_aware: bool = True,
    category: Any = None,
    tie_mode: str = "group",
) -> float:
    """101-point interpolated AP (COCO-style recall grid), at a single IoU."""
    recalls, precisions, _ = _pr_points(
        predictions,
        ground_truths,
        iou_threshold=iou_threshold,
        class_aware=class_aware,
        category=category,
        tie_mode=tie_mode,
    )
    if not recalls:
        return 0.0
    env = _envelope(recalls, precisions)
    total = 0.0
    for step in range(101):
        target = step / 100.0
        best = 0.0
        for recall, precision in zip(recalls, env):
            if recall >= target:
                best = max(best, precision)
        total += best
    return float(total / 101.0)


def ap_macro(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float = 0.50,
    tie_mode: str = "group",
) -> float:
    """Unweighted mean of per-category AP over categories present in ground truth."""
    categories = list(dict.fromkeys(g.category for g in ground_truths))
    if not categories:
        return 0.0
    return float(
        np.mean(
            [
                ap_all_point(
                    predictions,
                    ground_truths,
                    iou_threshold=iou_threshold,
                    class_aware=True,
                    category=category,
                    tie_mode=tie_mode,
                )
                for category in categories
            ]
        )
    )


def ap_micro(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float = 0.50,
    tie_mode: str = "group",
) -> float:
    """Pooled (global) AP: one PR curve over every category's predictions and GTs."""
    return ap_all_point(
        predictions,
        ground_truths,
        iou_threshold=iou_threshold,
        class_aware=True,
        category=None,
        tie_mode=tie_mode,
    )


def ap_category_balanced_sequence_mean(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float = 0.50,
    tie_mode: str = "group",
) -> float:
    """Category-balanced macro of per-sequence AP50 (three-level aggregation).

    Levels: frame -> sequence (pooled within sequence) -> category (unweighted
    mean over that category's sequences) -> population (unweighted mean over
    categories present in ground truth). Sequences with no ground truth for a
    category do not enter that category's mean, so a GT-free sequence cannot be
    scored as a perfect detection.

    This is the estimand whose uncertainty a sequence-level paired bootstrap can
    actually describe, because every resampling unit contributes one AP50 value
    per category.
    """
    preds = list(predictions)
    gts = list(ground_truths)
    categories = list(dict.fromkeys(g.category for g in gts))
    per_category: list[float] = []
    for category in categories:
        sequence_ids = list(
            dict.fromkeys(g.sequence_id for g in gts if g.category == category)
        )
        values: list[float] = []
        for sequence_id in sequence_ids:
            sequence_preds = [p for p in preds if p.sequence_id == sequence_id]
            sequence_gts = [
                g
                for g in gts
                if g.sequence_id == sequence_id and g.category == category
            ]
            if not sequence_gts:
                continue
            values.append(
                ap_all_point(
                    sequence_preds,
                    sequence_gts,
                    iou_threshold=iou_threshold,
                    class_aware=True,
                    category=category,
                    tie_mode=tie_mode,
                )
            )
        if values:
            per_category.append(float(np.mean(values)))
    if not per_category:
        return 0.0
    return float(np.mean(per_category))


def ap_empty_gt_convention(policy: str, has_predictions: bool) -> float | None:
    """Reference values for the empty-ground-truth cases, by named policy.

    ``policy="vacuous_one"``   -> 1.0 with no predictions, 0.0 otherwise (pre-2026-11-28 evaluator).
    ``policy="undefined"``     -> None (sequence excluded from aggregation).
    ``policy="zero"``          -> 0.0 regardless of predictions.
    """
    if policy == "vacuous_one":
        return 1.0 if not has_predictions else 0.0
    if policy == "undefined":
        return None
    if policy == "zero":
        return 0.0
    raise ValueError("unknown empty-GT policy")


def ap_variants(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Side-by-side sensitivity table over the competing conventions.

    Reports integration convention x aggregation x tie handling, so the spread
    between conventions is visible before any convention is frozen.
    """
    categories = list(dict.fromkeys(g.category for g in ground_truths))
    per_category_index = {
        str(category): ap_all_point(
            predictions,
            ground_truths,
            iou_threshold=iou_threshold,
            category=category,
            tie_mode="index",
        )
        for category in categories
    }
    per_category_group = {
        str(category): ap_all_point(
            predictions,
            ground_truths,
            iou_threshold=iou_threshold,
            category=category,
            tie_mode="group",
        )
        for category in categories
    }
    macro_group = float(np.mean(list(per_category_group.values()))) if per_category_group else 0.0
    values = {
        "all_point_macro_group_ties": macro_group,
        "all_point_micro_group_ties": ap_micro(predictions, ground_truths, iou_threshold=iou_threshold),
        "all_point_macro_index_ties": ap_macro(
            predictions, ground_truths, iou_threshold=iou_threshold, tie_mode="index"
        ),
        "eleven_point_macro_group_ties": float(
            np.mean(
                [
                    ap_eleven_point(
                        predictions, ground_truths, iou_threshold=iou_threshold, category=category
                    )
                    for category in categories
                ]
            )
            if categories
            else 0.0
        ),
        "hundred_point_macro_group_ties": float(
            np.mean(
                [
                    ap_hundred_point(
                        predictions, ground_truths, iou_threshold=iou_threshold, category=category
                    )
                    for category in categories
                ]
            )
            if categories
            else 0.0
        ),
    }
    return {
        "n_categories": len(categories),
        "n_predictions": len(predictions),
        "n_ground_truths": len(ground_truths),
        "per_category_all_point_index_ties": per_category_index,
        "per_category_all_point_group_ties": per_category_group,
        "values": values,
        "spread": float(max(values.values()) - min(values.values())) if values else 0.0,
    }
