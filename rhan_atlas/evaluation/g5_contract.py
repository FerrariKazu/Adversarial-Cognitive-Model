"""Confirmatory evaluation contract for G5-v2 (S-05, S-06, S-11).

This module makes the approved output contract executable:

* an authoritative frame manifest with a recorded content hash;
* mandatory frame identity on every candidate and ground-truth box;
* bidirectional referential integrity between the manifest, candidates and
  ground truth, including explicit representation of empty frames;
* exactly the preregistered number of emitted candidates per frame (64);
* fail-closed handling of missing records, zero candidates, GT-free sequences
  and empty populations;
* a confirmatory AP50 and calibration entry point that runs the checks before
  computing any metric.

Nothing here opens a holdout, acquires data, trains a model or produces G5
evidence. It validates synthetic or development populations only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from rhan_atlas.evaluation.aggregation import (
    CategoryBalancedPairedReport,
    CategoryBalancedReport,
    category_balanced_sequence_ap50_paired_report,
    category_balanced_sequence_ap50_report,
)
from rhan_atlas.evaluation.detection import (
    DetectionCandidate,
    EmptyGroundTruthError,
    FrameIdentityError,
    GroundTruth,
    OutputContractError,
)
from rhan_atlas.evaluation.detection_calibration import (
    DetectionCalibrationResult,
    evaluate_detection_calibration,
)
from rhan_atlas.serialization.canonical import canonical_json_bytes, sha256_bytes

FRAME_MANIFEST_SCHEMA = "rhan-g5-frame-manifest/v1"


@dataclass(frozen=True)
class FrameRecord:
    """One authoritative evaluated frame, including explicitly empty frames."""

    sequence_id: str
    frame_id: str
    has_ground_truth: bool

    def __post_init__(self) -> None:
        if not isinstance(self.sequence_id, str) or not self.sequence_id.strip():
            raise FrameIdentityError("frame manifest record requires a non-empty string sequence_id")
        if not isinstance(self.frame_id, str) or not self.frame_id.strip():
            raise FrameIdentityError("frame manifest record requires a non-empty string frame_id")
        if not isinstance(self.has_ground_truth, bool):
            raise FrameIdentityError("has_ground_truth must be an explicit boolean")

    @property
    def key(self) -> tuple[str, str]:
        return (str(self.sequence_id), str(self.frame_id))

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence_id": str(self.sequence_id),
            "frame_id": str(self.frame_id),
            "has_ground_truth": self.has_ground_truth,
        }


@dataclass(frozen=True)
class FrameManifest:
    """Authoritative frame population with a canonical content hash.

    ``sequence_categories`` is the authoritative sequence-to-category assignment.
    When present it fixes the category set and sequence population before any AP
    value is seen (S-02); when absent, categories are derived from ground truth
    for development diagnostics only.
    """

    frames: tuple[FrameRecord, ...]
    sequence_categories: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if not self.frames:
            raise FrameIdentityError("a frame manifest must contain at least one frame")
        keys = [frame.key for frame in self.frames]
        if len(keys) != len(set(keys)):
            duplicates = sorted({key for key in keys if keys.count(key) > 1})
            raise FrameIdentityError(f"duplicate frame identifiers in manifest: {duplicates}")
        sequences = {frame.sequence_id for frame in self.frames}
        if self.sequence_categories is not None:
            if not isinstance(self.sequence_categories, Mapping):
                raise FrameIdentityError("sequence_categories must be a mapping")
            mapping: dict[str, str] = {}
            for key, value in self.sequence_categories.items():
                if not isinstance(key, str) or not key.strip():
                    raise FrameIdentityError(
                        f"sequence category key must be a non-empty string, got {key!r}"
                    )
                if not isinstance(value, str) or not value.strip():
                    raise FrameIdentityError(
                        f"sequence category value must be a non-empty string, got {value!r}"
                    )
                mapping[key] = value
            unknown = sorted(set(mapping) - sequences)
            if unknown:
                raise FrameIdentityError(
                    f"category assignment names sequences absent from the manifest: {unknown}"
                )
            if len(set(mapping.values())) == 0:
                raise FrameIdentityError("sequence category assignment is empty")
            object.__setattr__(self, "sequence_categories", mapping)

    @classmethod
    def from_rows(
        cls,
        rows: Sequence[Mapping[str, Any]],
        *,
        sequence_categories: Mapping[str, str] | None = None,
    ) -> "FrameManifest":
        frames = tuple(
            FrameRecord(
                sequence_id=row["sequence_id"],
                frame_id=row["frame_id"],
                has_ground_truth=row["has_ground_truth"],
            )
            for row in rows
        )
        if any(not isinstance(row.get("sequence_id"), str) for row in rows) or any(
            not isinstance(row.get("frame_id"), str) for row in rows
        ):
            raise FrameIdentityError("manifest rows must use string sequence_id and frame_id")
        return cls(frames=frames, sequence_categories=sequence_categories)

    @property
    def frame_keys(self) -> tuple[tuple[str, str], ...]:
        return tuple(frame.key for frame in self.frames)

    @property
    def sequence_ids(self) -> tuple[str, ...]:
        return tuple(sorted({frame.sequence_id for frame in self.frames}))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": FRAME_MANIFEST_SCHEMA,
            "frame_count": len(self.frames),
            "frames": [
                frame.to_dict() for frame in sorted(self.frames, key=lambda f: f.key)
            ],
        }
        if self.sequence_categories is not None:
            payload["sequence_categories"] = dict(sorted(self.sequence_categories.items()))
        return payload

    def sha256(self) -> str:
        return sha256_bytes(canonical_json_bytes(self.to_dict()))

    def verify_hash(self, expected_sha256: str) -> str:
        actual = self.sha256()
        if actual != str(expected_sha256):
            raise FrameIdentityError(
                f"frame manifest hash mismatch: expected {expected_sha256}, got {actual}"
            )
        return actual


@dataclass(frozen=True)
class PopulationReport:
    """Integrity report produced before any confirmatory metric is computed."""

    manifest_sha256: str
    frame_count: int
    candidate_count: int
    ground_truth_count: int
    empty_frames: tuple[str, ...] = ()
    ground_truth_free_sequences: tuple[str, ...] = ()
    candidates_per_frame: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_sha256": self.manifest_sha256,
            "frame_count": self.frame_count,
            "candidate_count": self.candidate_count,
            "ground_truth_count": self.ground_truth_count,
            "empty_frames": list(self.empty_frames),
            "ground_truth_free_sequences": list(self.ground_truth_free_sequences),
            "candidates_per_frame": dict(self.candidates_per_frame),
        }


def _record_key(record: Any) -> tuple[str, str]:
    sequence_id = getattr(record, "sequence_id", None)
    frame_id = getattr(record, "frame_id", None)
    if not isinstance(sequence_id, str) or not sequence_id.strip():
        raise FrameIdentityError(
            f"sequence_id must be a non-empty string on every evaluation record; "
            f"got {sequence_id!r}"
        )
    if not isinstance(frame_id, str) or not frame_id.strip():
        raise FrameIdentityError(
            f"frame_id must be a non-empty string on every evaluation record; "
            f"got {frame_id!r} for sequence {sequence_id!r} (S-11)"
        )
    return (sequence_id, frame_id)


def _frame_label(key: tuple[str, str]) -> str:
    return f"{key[0]}/{key[1]}"


def check_evaluation_contract(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    manifest: FrameManifest,
    expected_candidates_per_frame: int = 64,
    expected_manifest_sha256: str | None = None,
    enforce_ground_truth_free: bool = True,
    failed_sequences: Sequence[str] = (),
) -> PopulationReport:
    """Enforce S-05/S-06/S-11 before evaluation.

    Raises on a recorded inference failure, any missing, unknown, duplicate or
    inconsistent identifier, a manifest frame with no candidate record, any
    per-frame candidate count other than ``expected_candidates_per_frame``, and
    (when ``enforce_ground_truth_free`` is true) any entirely GT-free sequence.
    """
    if expected_candidates_per_frame is None:
        raise ValueError(
            "expected_candidates_per_frame is mandatory; None disables the S-05 "
            "candidate-count integrity check"
        )
    if not isinstance(expected_candidates_per_frame, int) or isinstance(
        expected_candidates_per_frame, bool
    ):
        raise ValueError("expected_candidates_per_frame must be an integer")
    failures = sorted({str(sequence_id) for sequence_id in failed_sequences})
    if failures:
        raise OutputContractError(
            f"inference failure recorded for sequences {failures}; the evaluation "
            "aborts and reports no metric (S-06)"
        )
    manifest_hash = manifest.sha256()
    if expected_manifest_sha256 is not None:
        manifest.verify_hash(expected_manifest_sha256)

    manifest_by_key = {frame.key: frame for frame in manifest.frames}
    manifest_sequences = set(manifest.sequence_ids)

    per_frame_candidates: dict[tuple[str, str], int] = {key: 0 for key in manifest_by_key}
    per_frame_gt: dict[tuple[str, str], int] = {key: 0 for key in manifest_by_key}
    candidate_ids: set[tuple[str, str, str]] = set()
    gt_ids: set[tuple[str, str, str]] = set()

    for candidate in predictions:
        key = _record_key(candidate)
        if key not in manifest_by_key:
            raise FrameIdentityError(
                f"candidate frame {_frame_label(key)} is not in the authoritative manifest"
            )
        per_frame_candidates[key] += 1
        if candidate.candidate_id is not None:
            identifier = (key[0], key[1], str(candidate.candidate_id))
            if identifier in candidate_ids:
                raise OutputContractError(
                    f"duplicate candidate_id {candidate.candidate_id!r} in frame "
                    f"{_frame_label(key)}"
                )
            candidate_ids.add(identifier)
        if manifest.sequence_categories is not None:
            expected_category = manifest.sequence_categories.get(key[0])
            if expected_category is not None and str(candidate.category) != expected_category:
                raise FrameIdentityError(
                    f"candidate category {candidate.category!r} does not match the manifest "
                    f"assignment {expected_category!r} for sequence {key[0]!r}"
                )

    for truth in ground_truths:
        key = _record_key(truth)
        if key not in manifest_by_key:
            raise FrameIdentityError(
                f"ground-truth frame {_frame_label(key)} is not in the authoritative manifest"
            )
        if not manifest_by_key[key].has_ground_truth:
            raise FrameIdentityError(
                f"ground truth supplied for frame {_frame_label(key)} that the manifest "
                "marks as empty"
            )
        per_frame_gt[key] += 1
        if truth.gt_id is not None:
            identifier = (key[0], key[1], str(truth.gt_id))
            if identifier in gt_ids:
                raise OutputContractError(
                    f"duplicate gt_id {truth.gt_id!r} in frame {_frame_label(key)}"
                )
            gt_ids.add(identifier)
        if manifest.sequence_categories is not None:
            expected_category = manifest.sequence_categories.get(key[0])
            if expected_category is not None and str(truth.category) != expected_category:
                raise FrameIdentityError(
                    f"ground-truth category {truth.category!r} does not match the manifest "
                    f"assignment {expected_category!r} for sequence {key[0]!r}"
                )

    for key, frame in manifest_by_key.items():
        if frame.has_ground_truth and per_frame_gt[key] == 0:
            raise FrameIdentityError(
                f"manifest frame {_frame_label(key)} is marked as having ground truth "
                "but no ground-truth record was supplied"
            )
        count = per_frame_candidates[key]
        if count != expected_candidates_per_frame:
            raise OutputContractError(
                f"frame {_frame_label(key)} emitted {count} candidates; the contract "
                f"requires exactly {expected_candidates_per_frame} (S-05)"
            )

    ground_truth_sequences = {_record_key(truth)[0] for truth in ground_truths}
    gt_free = tuple(sorted(manifest_sequences - ground_truth_sequences))
    if enforce_ground_truth_free and gt_free:
        raise EmptyGroundTruthError(
            "confirmatory population contains entirely GT-free sequences "
            f"{list(gt_free)}; zero are permitted (S-03)"
        )

    empty_frames = tuple(
        _frame_label(frame.key)
        for frame in sorted(manifest.frames, key=lambda f: f.key)
        if not frame.has_ground_truth
    )
    return PopulationReport(
        manifest_sha256=manifest_hash,
        frame_count=len(manifest.frames),
        candidate_count=len(predictions),
        ground_truth_count=len(ground_truths),
        empty_frames=empty_frames,
        ground_truth_free_sequences=gt_free,
        candidates_per_frame={
            _frame_label(key): per_frame_candidates[key]
            for key in sorted(per_frame_candidates)
        },
    )


def evaluate_confirmatory_ap50(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    manifest: FrameManifest,
    iou_threshold: float = 0.50,
    expected_candidates_per_frame: int = 64,
    expected_manifest_sha256: str | None = None,
    failed_sequences: Sequence[str] = (),
) -> dict[str, Any]:
    """Run the contract, then the approved single-arm category-balanced AP50.

    This entry point evaluates one population. It is not a paired comparison and
    must not be presented as one (S-09); use
    :func:`evaluate_confirmatory_paired_ap50` for a candidate/comparator gate.
    """
    if expected_manifest_sha256 is None:
        raise ValueError(
            "confirmatory AP requires the preregistered frame-manifest hash; "
            "None disables S-11 hash verification"
        )
    if manifest.sequence_categories is None:
        raise FrameIdentityError(
            "confirmatory AP requires the authoritative sequence-to-category "
            "assignment; categories cannot be inferred (S-02/S-04)"
        )
    report = check_evaluation_contract(
        predictions,
        ground_truths,
        manifest=manifest,
        expected_candidates_per_frame=expected_candidates_per_frame,
        expected_manifest_sha256=expected_manifest_sha256,
        enforce_ground_truth_free=True,
        failed_sequences=failed_sequences,
    )
    estimand: CategoryBalancedReport = category_balanced_sequence_ap50_report(
        predictions,
        ground_truths,
        iou_threshold=iou_threshold,
        sequence_categories=manifest.sequence_categories,
        confirmatory=True,
    )
    return {
        "schema": "rhan-g5-confirmatory-ap50/v1",
        "estimand": "category_balanced_sequence_ap50",
        "ap_integration": "all_point",
        "value": estimand.value,
        "per_category": estimand.per_category,
        "per_sequence": estimand.per_sequence,
        "excluded_gt_free_sequences": list(estimand.excluded_gt_free_sequences),
        "excluded_categories": list(estimand.excluded_categories),
        "population_report": report.to_dict(),
    }


def evaluate_confirmatory_ap50_provenanced(
    candidate_predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    manifest: FrameManifest,
    query_provenance: Any,
    inference_spec: Any,
    raw_artifact_dir: Any,
    expected_manifest_sha256: str | None = None,
    expected_provenance_sha256: str | None = None,
    iou_threshold: float = 0.50,
    expected_candidates_per_frame: int = 64,
    failed_sequences: Sequence[str] = (),
) -> dict[str, Any]:
    """Confirmatory AP50 gated by the full F-10 64-query provenance contract.

    This is the entry point intended for a genuine G5 candidate population.  It
    verifies that every candidate is exactly the declared decoder's output for
    its original query slot and content-addressed raw artifact before any AP
    value is computed, then delegates to :func:`evaluate_confirmatory_ap50`.
    """
    if expected_manifest_sha256 is None or expected_provenance_sha256 is None:
        raise ValueError(
            "provenanced confirmatory AP requires the preregistered frame-manifest "
            "and provenance-manifest hashes; None disables hash verification"
        )
    # Imported lazily so the inference package can import the evaluation
    # contract for its manifest types without a module cycle.
    from rhan_atlas.inference.provenance import verify_query_provenance

    provenance_report = verify_query_provenance(
        candidate_predictions,
        manifest,
        query_provenance,
        inference_spec,
        raw_artifact_dir,
        expected_frame_manifest_sha256=expected_manifest_sha256,
        expected_provenance_sha256=expected_provenance_sha256,
    )
    result = evaluate_confirmatory_ap50(
        candidate_predictions,
        ground_truths,
        manifest=manifest,
        expected_manifest_sha256=expected_manifest_sha256,
        iou_threshold=iou_threshold,
        expected_candidates_per_frame=expected_candidates_per_frame,
        failed_sequences=failed_sequences,
    )
    result["query_provenance"] = provenance_report.to_dict()
    return result


def evaluate_confirmatory_paired_ap50(
    candidate_predictions: Sequence[DetectionCandidate],
    comparator_predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    manifest: FrameManifest,
    iou_threshold: float = 0.50,
    expected_candidates_per_frame: int = 64,
    expected_manifest_sha256: str | None = None,
    failed_sequences: Sequence[str] = (),
) -> dict[str, Any]:
    """Confirmatory paired candidate/comparator AP50 under S-02/S-09.

    Both arms are checked against the same contract population, and the paired
    report refuses differing scored-sequence, category, exclusion or
    ground-truth populations, so an independent evaluation of the two arms
    cannot be represented as a valid paired comparison (F-05).
    """
    if expected_manifest_sha256 is None:
        raise ValueError(
            "confirmatory paired AP requires the preregistered frame-manifest "
            "hash; None disables S-11 hash verification"
        )
    if manifest.sequence_categories is None:
        raise FrameIdentityError(
            "confirmatory paired AP requires the authoritative "
            "sequence-to-category assignment; categories cannot be inferred "
            "(S-02/S-04)"
        )
    candidate_report = check_evaluation_contract(
        candidate_predictions,
        ground_truths,
        manifest=manifest,
        expected_candidates_per_frame=expected_candidates_per_frame,
        expected_manifest_sha256=expected_manifest_sha256,
        enforce_ground_truth_free=True,
        failed_sequences=failed_sequences,
    )
    comparator_report = check_evaluation_contract(
        comparator_predictions,
        ground_truths,
        manifest=manifest,
        expected_candidates_per_frame=expected_candidates_per_frame,
        expected_manifest_sha256=expected_manifest_sha256,
        enforce_ground_truth_free=True,
        failed_sequences=failed_sequences,
    )
    if candidate_report.manifest_sha256 != comparator_report.manifest_sha256:
        raise OutputContractError("candidate and comparator manifest hashes differ")
    paired: CategoryBalancedPairedReport = (
        category_balanced_sequence_ap50_paired_report(
            candidate_predictions,
            comparator_predictions,
            ground_truths,
            iou_threshold=iou_threshold,
            sequence_categories=manifest.sequence_categories,
            confirmatory=True,
        )
    )
    return {
        "schema": "rhan-g5-confirmatory-paired-ap50/v1",
        "estimand": "category_balanced_sequence_ap50",
        "ap_integration": "all_point",
        "candidate_value": paired.candidate.value,
        "comparator_value": paired.comparator.value,
        "delta": paired.delta,
        "per_category_candidate": paired.candidate.per_category,
        "per_category_comparator": paired.comparator.per_category,
        "per_sequence": {
            key: {"candidate": value[0], "comparator": value[1]}
            for key, value in paired.per_sequence.items()
        },
        "population_report": candidate_report.to_dict(),
    }


def evaluate_confirmatory_calibration(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    manifest: FrameManifest,
    iou_threshold: float = 0.50,
    expected_candidates_per_frame: int = 64,
    expected_manifest_sha256: str | None = None,
    prior: float | None = None,
    failed_sequences: Sequence[str] = (),
) -> dict[str, Any]:
    """Run the contract, then the fail-closed detection calibration metrics."""
    if expected_manifest_sha256 is None:
        raise ValueError(
            "confirmatory calibration requires the preregistered frame-manifest "
            "hash; None disables S-11 hash verification"
        )
    report = check_evaluation_contract(
        predictions,
        ground_truths,
        manifest=manifest,
        expected_candidates_per_frame=expected_candidates_per_frame,
        expected_manifest_sha256=expected_manifest_sha256,
        enforce_ground_truth_free=True,
        failed_sequences=failed_sequences,
    )
    result: DetectionCalibrationResult = evaluate_detection_calibration(
        predictions,
        ground_truths,
        iou_threshold=iou_threshold,
        class_aware=True,
        prior=prior,
    )
    expected_sequences = set(manifest.sequence_ids)
    if set(result.per_sequence) != expected_sequences:
        raise OutputContractError(
            "calibration sequence coverage does not match the manifest: "
            f"missing={sorted(expected_sequences - set(result.per_sequence))}, "
            f"extra={sorted(set(result.per_sequence) - expected_sequences)}"
        )
    return {
        "schema": "rhan-g5-confirmatory-calibration/v1",
        "ece": result.ece,
        "aggregated_ece": result.aggregated_ece,
        "brier": result.brier,
        "aggregated_brier": result.aggregated_brier,
        "nll": result.nll,
        "aggregated_nll": result.aggregated_nll,
        "n_candidates": result.n_candidates,
        "n_tp": result.n_tp,
        "n_fp": result.n_fp,
        "n_missed_gt": result.n_missed_gt,
        "per_sequence": result.per_sequence,
        "population_report": report.to_dict(),
    }
