"""Preregistration record for the G5-v2 baseline-relative AP50 gate.

The record must be created and hashed before any test access. Margin M and
confirmatory sample size are not invented here; they remain None until frozen.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from rhan_atlas.serialization.canonical import canonical_json_bytes, sha256_bytes


@dataclass
class PreregistrationRecord:
    version: str = "g5-preregistration-v1"
    comparator_name: str = ""
    comparator_code_hash: str | None = None
    comparator_weights_hash: str | None = None
    metric: str = "AP50"
    direction: str = "superiority"
    matching_protocol: str = (
        "IoU>=0.50, one-to-one, same category, descending confidence groups, "
        "maximum-cardinality then total-IoU then canonical-ID tie-break"
    )
    iou_threshold: float = 0.50
    margin_m: float | None = None
    uncertainty_method: str = "paired sequence bootstrap"
    resample_count: int = 1000
    confidence_level: float = 0.95
    sample_size_inputs: dict[str, Any] | None = None
    sample_size: int | None = None
    holdout_population: str | None = None
    exclusion_list: tuple[str, ...] = ()
    artifact_hashes: dict[str, str] | None = None
    frozen: bool = False
    created_at: str | None = None

    def __post_init__(self) -> None:
        if self.created_at is None:
            self.created_at = datetime.now(timezone.utc).isoformat()

    def __setattr__(self, name: str, value: Any) -> None:
        # A frozen record is immutable: no field may change after freeze.
        if name != "frozen" and getattr(self, "frozen", False):
            raise ValueError("frozen preregistration record cannot be modified")
        super().__setattr__(name, value)

    def validate(self, *, require_frozen: bool = False) -> None:
        if not self.comparator_name:
            raise ValueError("comparator_name is required")
        if self.resample_count < 1:
            raise ValueError("resample_count must be positive")
        if not (0.0 < self.confidence_level < 1.0):
            raise ValueError("confidence_level must be in (0,1)")
        if self.iou_threshold <= 0 or self.iou_threshold > 1:
            raise ValueError("iou_threshold must be in (0,1]")
        if self.frozen or require_frozen:
            if self.margin_m is None:
                raise ValueError("frozen preregistration requires margin_m")
            if self.sample_size_inputs is None:
                raise ValueError("frozen preregistration requires sample_size_inputs")
            if self.holdout_population is None:
                raise ValueError("frozen preregistration requires holdout_population")
            if self.comparator_code_hash is None:
                raise ValueError("frozen preregistration requires comparator_code_hash")
            if self.artifact_hashes is None:
                raise ValueError("frozen preregistration requires artifact_hashes")
            if self.frozen and self.margin_m is not None and self.margin_m < 0:
                raise ValueError("margin_m must be non-negative")

    def freeze(self) -> "PreregistrationRecord":
        self.validate(require_frozen=True)
        self.frozen = True
        return self

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    def canonical_sha256(self) -> str:
        return sha256_bytes(self.canonical_bytes())

    def matches_hash(self, stored_hash: str) -> bool:
        """Return True iff the record's canonical hash equals ``stored_hash``."""
        return self.canonical_sha256() == str(stored_hash)


CONVENTION_CHOICES: dict[str, tuple[str, ...]] = {
    "ap_integration": ("all_point", "eleven_point", "hundred_point"),
    "ap_estimand": (
        "category_balanced_sequence_mean",
        "sequence_mean",
        "pooled_category_macro",
        "micro",
    ),
    "empty_gt_policy": ("exclude", "zero", "vacuous_one"),
    "tie_breaking": ("tied_group_canonical_id", "index_order"),
    "candidate_population": ("all_queries", "top_k", "thresholded"),
    "calibration_empty_sequence_policy": (
        "abort_on_failure_exclude_empty",
        "skip",
        "zero",
        "undefined",
    ),
    "ece_acceptance": ("point", "upper_bound", "point_and_upper_bound"),
    "brier_acceptance": ("two_sided", "one_sided", "point"),
    "ap50_acceptance_rule": (
        "rule_a_lcb_gt_margin",
        "point_ge_margin_and_lcb_greater_than_zero",
    ),
    # S-09 numerical conventions (F-13): the resampling machinery must be
    # reproducible on a different machine, so the PRNG, the draw order and the
    # quantile rule are part of the frozen record, not an implementation detail.
    "prng_convention": ("pcg64",),
    "draw_order": ("per_category_sequential_integers",),
    "quantile_convention": ("linear",),
}

#: The four content hashes a frozen v2 preregistration must record (F-13).
MANDATORY_ARTIFACT_HASH_FIELDS = (
    "evaluator_manifest_sha256",
    "test_suite_sha256",
    "dependency_lock_sha256",
    "frame_manifest_sha256",
)

ANALYSIS_PLAN_KEYS = (
    "endpoint",
    "alpha",
    "power",
    "sidedness",
    "test_procedure",
    "clustering_adjustment",
    "exclusion_rate",
    "design_effect",
    "prior_estimation_population_sha256",
)


@dataclass
class G5V2PreregistrationRecord(PreregistrationRecord):
    """G5-v2 record: a frozen record must name every evaluation convention.

    The S-01…S-11 decisions are recorded in
    ``14_VALIDATION/G5_OWNER_DECISION_RECORD_2026-11-28.md``; this record still
    requires a frozen v2 plan to name every choice explicitly, state whether the
    sample size is resolved, and contain a complete statistical analysis plan.
    ``frozen`` cannot be set until those hold, and a frozen record cannot be
    modified.
    """

    version: str = "g5-preregistration-v2"
    ap_integration: str = ""
    ap_estimand: str = ""
    empty_gt_policy: str = ""
    tie_breaking: str = ""
    candidate_population: str = ""
    calibration_empty_sequence_policy: str = ""
    ece_acceptance: str = ""
    brier_acceptance: str = ""
    ap50_acceptance_rule: str = ""
    prng_convention: str = ""
    draw_order: str = ""
    quantile_convention: str = ""
    sample_size_status: str = "unresolved"
    sample_size_unresolved_reason: str = ""
    power_model_version: str = ""
    analysis_plan: dict[str, Any] | None = None
    metric_definitions: dict[str, str] | None = None
    model_identity: dict[str, str] | None = None
    dataset_identity: dict[str, str] | None = None
    frozen_at_utc: str | None = None
    # F-13: the gate may only be frozen against pinned evaluation machinery.
    evaluator_manifest_sha256: str | None = None
    test_suite_sha256: str | None = None
    dependency_lock_sha256: str | None = None
    frame_manifest_sha256: str | None = None
    resample_seed: int | None = None

    def validate(self, *, require_frozen: bool = False) -> None:
        super().validate(require_frozen=require_frozen)
        if not (self.frozen or require_frozen):
            return
        for name, choices in CONVENTION_CHOICES.items():
            value = getattr(self, name)
            if value not in choices:
                raise ValueError(
                    f"frozen preregistration requires {name} to be one of {choices}, got {value!r}"
                )
        for field in MANDATORY_ARTIFACT_HASH_FIELDS:
            value = getattr(self, field)
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError(
                    f"frozen preregistration requires {field} to be a 64-character SHA-256, "
                    f"got {value!r}"
                )
            try:
                int(value, 16)
            except ValueError as exc:
                raise ValueError(f"{field} must be hexadecimal") from exc
        if not isinstance(self.resample_seed, int) or isinstance(self.resample_seed, bool):
            raise ValueError(
                "frozen preregistration requires an integer resample_seed so the "
                "bootstrap is reproducible"
            )
        if self.sample_size_status not in ("resolved", "unresolved"):
            raise ValueError("sample_size_status must be 'resolved' or 'unresolved'")
        if self.sample_size_status == "resolved":
            if not isinstance(self.sample_size, int) or self.sample_size < 1:
                raise ValueError("a resolved sample size must be a positive integer")
            if not self.power_model_version.strip():
                raise ValueError("a resolved sample size requires power_model_version")
        else:
            if self.sample_size is not None:
                raise ValueError("sample_size must be None while it is unresolved")
            if not self.sample_size_unresolved_reason.strip():
                raise ValueError("an unresolved sample size requires a recorded reason")
        if not self.analysis_plan:
            raise ValueError("frozen preregistration requires analysis_plan")
        missing = [k for k in ANALYSIS_PLAN_KEYS if k not in self.analysis_plan]
        if missing:
            raise ValueError(f"analysis_plan missing keys: {missing}")
        if any(self.analysis_plan[k] in (None, "") for k in ANALYSIS_PLAN_KEYS):
            raise ValueError("analysis_plan values must be filled in, not null")
        for name in ("metric_definitions", "model_identity", "dataset_identity"):
            value = getattr(self, name)
            if not value:
                raise ValueError(f"frozen preregistration requires {name}")
            if any(not str(v).strip() for v in value.values()):
                raise ValueError(f"{name} values must be non-empty")
        if self.version != "g5-preregistration-v2":
            raise ValueError("G5V2PreregistrationRecord must use version g5-preregistration-v2")

    def freeze(self) -> "G5V2PreregistrationRecord":
        self.validate(require_frozen=True)
        self.frozen_at_utc = datetime.now(timezone.utc).isoformat()
        self.frozen = True
        return self

    def verify_unchanged(self, expected_sha256: str) -> None:
        if not self.matches_hash(expected_sha256):
            raise ValueError("frozen preregistration record has been modified")