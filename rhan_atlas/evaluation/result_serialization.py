"""Reproducible result serialization for G5-v2 evaluations."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rhan_atlas.evaluation.acceptance import ap50_rule_a_decision
from rhan_atlas.serialization.canonical import (
    atomic_write_json,
    canonical_json_bytes,
    sha256_bytes,
)


@dataclass
class G5EvaluationResult:
    contract_version: str = "g5-eval-v2"
    ap50_candidate: float = 0.0
    ap50_comparator: float = 0.0
    delta_ap50: float = 0.0
    ci_lower: float = 0.0
    ci_upper: float = 0.0
    margin_m: float | None = None
    ap50_acceptance_rule: str = "rule_a_lcb_gt_margin"
    passed: bool | None = None
    detection_calibration: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    ap50_bootstrap: dict[str, Any] | None = None
    created_at: str | None = None

    def __post_init__(self) -> None:
        if self.created_at is None:
            self.created_at = datetime.now(timezone.utc).isoformat()
        if self.delta_ap50 == 0.0 and self.ap50_candidate and self.ap50_comparator:
            self.delta_ap50 = self.ap50_candidate - self.ap50_comparator
        if self.ap50_acceptance_rule != "rule_a_lcb_gt_margin":
            raise ValueError(
                "unknown ap50_acceptance_rule; the approved rule is "
                "'rule_a_lcb_gt_margin' (S-09)"
            )
        if self.margin_m is not None:
            expected = bool(self.ci_lower > self.margin_m)
            if self.passed is None:
                self.passed = expected
            elif bool(self.passed) != expected:
                raise ValueError(
                    "passed is inconsistent with the S-09 acceptance calculation: "
                    f"ci_lower={self.ci_lower!r} margin_m={self.margin_m!r} "
                    f"implies passed={expected}, got {self.passed!r}"
                )

    @classmethod
    def from_category_balanced_paired_report(
        cls,
        report: Any,
        *,
        margin_m: float,
        n_resamples: int = 10000,
        seed: int = 0,
        alpha: float = 0.05,
        confirmatory: bool = True,
        detection_calibration: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        created_at: str | None = None,
    ) -> "G5EvaluationResult":
        """Build an S-09 result from a category-balanced paired report.

        The bootstrap is computed here, so the serialized lower bound and the
        pass flag come from the same replicate distribution and the same Rule A
        comparison. The full S-09 record (estimand, confidence level, resample
        count, seed, bound quantile, rule name) is stored under
        ``ap50_bootstrap`` and included in the canonical bytes.
        """
        bootstrap = report.bootstrap(
            n_resamples=n_resamples,
            seed=seed,
            alpha=alpha,
            confirmatory=confirmatory,
        )
        decision = ap50_rule_a_decision(bootstrap, margin=margin_m)
        return cls(
            ap50_candidate=float(report.candidate.value),
            ap50_comparator=float(report.comparator.value),
            delta_ap50=decision["delta_point"],
            ci_lower=decision["lcb95"],
            ci_upper=decision["ucb95"],
            margin_m=float(margin_m),
            ap50_acceptance_rule=decision["rule"],
            passed=decision["passed"],
            detection_calibration=dict(detection_calibration or {}),
            metadata=dict(metadata or {}),
            ap50_bootstrap={**bootstrap.to_dict(), "decision": decision},
            created_at=created_at,
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    def canonical_sha256(self) -> str:
        return sha256_bytes(self.canonical_bytes())


def serialize_result(result: G5EvaluationResult, path: str | Path) -> str:
    """Atomically serialize result as canonical JSON. Returns SHA-256 of bytes."""
    data = atomic_write_json(path, result.to_dict(), pretty=False)
    return sha256_bytes(data)