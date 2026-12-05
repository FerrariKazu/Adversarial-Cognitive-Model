"""Detection-factor calibration for G5-v2.

Calibration applies exclusively to the detection/objectness factor (D-0a).
Missed ground truth affects recall/AP but does not enter the calibration
population and does not receive fabricated scores.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from rhan_atlas.evaluation.detection import (
    DetectionCandidate,
    EmptyEvaluationPopulationError,
    GroundTruth,
    OutputContractError,
    match_detections,
)
from rhan_atlas.perception.calibration import (
    CalibrationArtifact,
    CalibrationError,
    ECE_BINS,
)


def binary_ece_bins(
    scores: np.ndarray | Sequence[float],
    targets: np.ndarray | Sequence[int],
    *,
    bins: int = ECE_BINS,
) -> list[dict[str, Any]]:
    """Per-bin breakdown of the binary ECE (all ``bins`` bins, including empty)."""
    s = np.asarray(scores, dtype=float).ravel()
    t = np.asarray(targets, dtype=float).ravel()
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = float(len(s)) if len(s) else 1.0
    out: list[dict[str, Any]] = []
    for index in range(bins):
        lower, upper = float(edges[index]), float(edges[index + 1])
        if index == bins - 1:
            mask = (s >= lower) & (s <= upper)
        else:
            mask = (s >= lower) & (s < upper)
        count = int(mask.sum())
        if count:
            conf = float(s[mask].mean())
            acc = float(t[mask].mean())
            contrib = (count / total) * abs(acc - conf)
        else:
            conf = 0.0
            acc = 0.0
            contrib = 0.0
        out.append(
            {
                "bin": index,
                "lower": lower,
                "upper": upper,
                "count": count,
                "confidence": conf,
                "accuracy": acc,
                "contribution": float(contrib),
            }
        )
    return out


def binary_ece(scores: np.ndarray | Sequence[float], targets: np.ndarray | Sequence[int], *, bins: int = ECE_BINS) -> float:
    s = np.asarray(scores, dtype=float).ravel()
    t = np.asarray(targets, dtype=float).ravel()
    if s.shape != t.shape or s.size == 0:
        raise ValueError("scores and targets must be non-empty and aligned")
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = float(len(s))
    ece = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        if index == bins - 1:
            mask = (s >= lower) & (s <= upper)
        else:
            mask = (s >= lower) & (s < upper)
        count = int(mask.sum())
        if count:
            ece += (count / total) * abs(float(t[mask].mean()) - float(s[mask].mean()))
    return float(ece)


def binary_brier(scores: np.ndarray | Sequence[float], targets: np.ndarray | Sequence[int]) -> float:
    s = np.asarray(scores, dtype=float).ravel()
    t = np.asarray(targets, dtype=float).ravel()
    if s.shape != t.shape or s.size == 0:
        raise ValueError("scores and targets must be non-empty and aligned")
    return float(np.mean((s - t) ** 2))


def binary_nll(scores: np.ndarray | Sequence[float], targets: np.ndarray | Sequence[int], *, eps: float = 1e-12) -> float:
    s = np.asarray(scores, dtype=float).ravel()
    t = np.asarray(targets, dtype=float).ravel()
    if s.shape != t.shape or s.size == 0:
        raise ValueError("scores and targets must be non-empty and aligned")
    s = np.clip(s, eps, 1.0 - eps)
    return float(-np.mean(t * np.log(s) + (1.0 - t) * np.log(1.0 - s)))


def detection_calibration_labels(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float = 0.50,
    class_aware: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (scores, binary_targets) for emitted candidates only.

    Target is 1 for TP (IoU>=threshold match), 0 for FP/duplicate/unmatched
    proposal. Missed ground truth is excluded (no fabricated row).
    """
    preds = list(predictions)
    scores = np.asarray([p.score for p in preds], dtype=float)
    targets = np.zeros(len(preds), dtype=float)
    if preds:
        match = match_detections(preds, ground_truths, iou_threshold=iou_threshold, class_aware=class_aware)
        for i, is_tp in enumerate(match.pred_is_tp):
            targets[i] = 1.0 if is_tp else 0.0
    return scores, targets


@dataclass
class DetectionCalibrationResult:
    ece: float
    brier: float
    nll: float
    n_candidates: int
    n_tp: int
    n_fp: int
    n_missed_gt: int = 0
    per_sequence: dict[Any, dict[str, float]] = None  # type: ignore[assignment]
    aggregated_ece: float = float("nan")
    aggregated_brier: float = float("nan")
    aggregated_nll: float = float("nan")
    prior: float | None = None
    prior_brier: float | None = None
    prior_nll: float | None = None
    aggregated_prior_brier: float | None = None
    aggregated_prior_nll: float | None = None

    def __post_init__(self) -> None:
        if self.per_sequence is None:
            self.per_sequence = {}


def _per_sequence_metrics(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float,
    class_aware: bool,
    prior: float | None = None,
) -> dict[Any, dict[str, float]]:
    seq_ids = list(dict.fromkeys([p.sequence_id for p in predictions] + [g.sequence_id for g in ground_truths]))
    out: dict[Any, dict[str, float]] = {}
    for sid in seq_ids:
        sp = [p for p in predictions if p.sequence_id == sid]
        sg = [g for g in ground_truths if g.sequence_id == sid]
        if not sp:
            # A sequence with ground truth but no emitted candidates violates the
            # output contract; it must not be silently dropped from the mean.
            if sg:
                raise OutputContractError(
                    f"sequence {sid!r} has ground truth but no emitted candidates; "
                    "zero candidates is an output-contract failure (S-05/S-06)"
                )
            continue
        scores, targets = detection_calibration_labels(sp, sg, iou_threshold=iou_threshold, class_aware=class_aware)
        entry: dict[str, float] = {
            "ece": binary_ece(scores, targets),
            "brier": binary_brier(scores, targets),
            "nll": binary_nll(scores, targets),
            "n": len(scores),
        }
        if prior is not None:
            p = float(prior)
            prior_arr = np.full_like(scores, p, dtype=float)
            entry["prior_brier"] = binary_brier(prior_arr, targets)
            entry["prior_nll"] = binary_nll(prior_arr, targets)
        out[sid] = entry
    return out


def evaluate_detection_calibration(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float = 0.50,
    class_aware: bool = True,
    prior: float | None = None,
) -> DetectionCalibrationResult:
    """Compute detection-factor calibration metrics on an evaluation population.

    Sequence-level: per-sequence metrics computed from pooled predictions of that
    sequence, then aggregated by unweighted mean across sequences.
    """
    preds = list(predictions)
    gts = list(ground_truths)
    if not preds:
        if gts:
            raise OutputContractError(
                "the evaluation population has ground truth but no emitted candidates; "
                "zero candidates is an output-contract failure (S-05/S-06)"
            )
        raise EmptyEvaluationPopulationError(
            "an empty evaluation population is an error, never a passing metric (S-06)"
        )

    scores, targets = detection_calibration_labels(preds, gts, iou_threshold=iou_threshold, class_aware=class_aware)

    ece = binary_ece(scores, targets)
    brier = binary_brier(scores, targets)
    nll = binary_nll(scores, targets)

    per_seq = _per_sequence_metrics(preds, gts, iou_threshold=iou_threshold, class_aware=class_aware, prior=prior)
    if per_seq:
        agg_ece = float(np.mean([m["ece"] for m in per_seq.values()]))
        agg_brier = float(np.mean([m["brier"] for m in per_seq.values()]))
        agg_nll = float(np.mean([m["nll"] for m in per_seq.values()]))
    else:
        agg_ece = agg_brier = agg_nll = float("nan")

    prior_brier = None
    prior_nll = None
    agg_prior_brier = None
    agg_prior_nll = None
    if prior is not None:
        p = float(prior)
        prior_arr = np.full_like(scores, p, dtype=float)
        prior_brier = binary_brier(prior_arr, targets) if len(scores) else float("nan")
        prior_nll = binary_nll(prior_arr, targets) if len(scores) else float("nan")
        if per_seq and "prior_brier" in next(iter(per_seq.values())):
            agg_prior_brier = float(np.mean([m["prior_brier"] for m in per_seq.values()]))
            agg_prior_nll = float(np.mean([m["prior_nll"] for m in per_seq.values()]))

    # missed ground truth count (coverage is not established by calibration)
    match = match_detections(preds, gts, iou_threshold=iou_threshold, class_aware=class_aware)
    n_missed = int(max(0, len(gts) - len(match.matched_gt_indices)))

    return DetectionCalibrationResult(
        ece=ece,
        brier=brier,
        nll=nll,
        n_candidates=len(scores),
        n_tp=int(targets.sum()) if len(targets) else 0,
        n_fp=int((1 - targets).sum()) if len(targets) else 0,
        n_missed_gt=n_missed,
        per_sequence=per_seq,
        aggregated_ece=agg_ece,
        aggregated_brier=agg_brier,
        aggregated_nll=agg_nll,
        prior=prior,
        prior_brier=prior_brier,
        prior_nll=prior_nll,
        aggregated_prior_brier=agg_prior_brier,
        aggregated_prior_nll=agg_prior_nll,
    )


def fit_objectness_calibration(
    *,
    logits: Any,
    targets: Any,
    fit_split: str,
    dataset_manifest_sha256: str,
    checkpoint_sha256: str,
    method: str = "temperature",
    prior: Any = None,
    provenance: str = "validation fit",
) -> CalibrationArtifact:
    """Fit a binary objectness calibration artifact (validation split only)."""
    import numpy as np

    arr = np.asarray(logits, dtype=float)
    t = np.asarray(targets, dtype=int)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise CalibrationError("objectness logits must have shape (N,2)")
    if fit_split != "validation":
        raise CalibrationError("calibration must be fitted on validation data only")
    return CalibrationArtifact.fit(
        head="objectness",
        logits=arr,
        targets=t,
        class_vocabulary=("0", "1"),
        fit_split=fit_split,
        dataset_manifest_sha256=dataset_manifest_sha256,
        checkpoint_sha256=checkpoint_sha256,
        method=method,
        prior=tuple(float(v) for v in prior) if prior is not None else None,
        provenance=provenance,
    )