"""Sequence-level exposure classification and quarantine enforcement.

G5-v2 needs a confirmatory population that no development activity has touched.
This module makes that requirement operational in two directions:

1. **Classification.** Every sequence with a recorded exposure is classified
   ``DEVELOPMENT_EXPLORATORY`` and can never be confirmatory-eligible. A
   sequence can only become confirmatory-eligible when it has no exposure
   record, has passed a near-duplicate audit against the full exposure set, and
   is covered by a recorded confirmatory-holdout authorization. The three
   conditions are checked separately; none implies another.

2. **Quarantine.** A sequence excluded from one partition for contamination must
   be excluded from every later manifest, including exploratory ones, unless a
   written, versioned exception exists. :class:`QuarantineRegistry` records the
   reason and evidence, and :meth:`QuarantineRegistry.require_clear` fails closed
   for any manifest that would reintroduce a quarantined sequence.

Nothing here deletes or rewrites a historical record. The registry is additive:
it describes what must not be reused and points at the evidence.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "rhan-atlas/g5-exposure-classification/v1"
QUARANTINE_SCHEMA = "rhan-atlas/g5-quarantine-registry/v1"

DEVELOPMENT_EXPLORATORY = "DEVELOPMENT_EXPLORATORY"
CONFIRMATORY_ELIGIBLE = "CONFIRMATORY_ELIGIBLE"

#: Reasons an unexposed sequence can still be ineligible for confirmation.
ELIGIBILITY_BLOCKERS = (
    "exposure_recorded",
    "near_duplicate_audit_not_passed",
    "holdout_authorization_not_recorded",
    "quarantined",
)


def canonical_json(payload: Any) -> str:
    """Canonical JSON used for every content hash in this module."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_json(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ExposureSource:
    """One recorded use of a sequence, with the purpose it served."""

    partition: str
    purpose: str
    frames: int | None = None
    role: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"partition": self.partition, "purpose": self.purpose}
        if self.frames is not None:
            payload["frames"] = int(self.frames)
        if self.role is not None:
            payload["role"] = self.role
        return payload


@dataclass(frozen=True)
class SequenceExposure:
    sequence_id: str
    category: str
    sources: tuple[ExposureSource, ...]
    annotation_exposure: str = "none_recorded"
    derived_feature_exposure: tuple[str, ...] = ()
    model_lineage: tuple[str, ...] = ()
    quarantined: bool = False

    def __post_init__(self) -> None:
        if not self.sources:
            raise ValueError(
                "SequenceExposure requires at least one source; unexposed sequences "
                "are represented as candidate pool members, not exposure records"
            )
        if self.annotation_exposure not in {"none_recorded", "metadata_only", "recorded"}:
            raise ValueError("unknown annotation_exposure value")

    @property
    def classification(self) -> str:
        return DEVELOPMENT_EXPLORATORY

    @property
    def usage_flags(self) -> dict[str, bool]:
        partitions = {s.role or s.partition for s in self.sources}
        return {
            "training": "train" in partitions,
            "selection": "validation" in partitions or "val" in partitions,
            "test": "test" in partitions,
            "pilot": "pilot" in partitions or "dev" in partitions,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence_id": self.sequence_id,
            "category": self.category,
            "classification": self.classification,
            "confirmatory_eligible": False,
            "quarantined": self.quarantined,
            "exposure_sources": [s.to_dict() for s in self.sources],
            "partitions": sorted({s.partition for s in self.sources}),
            "roles": sorted({s.role for s in self.sources if s.role}),
            "usage": self.usage_flags,
            "annotation_exposure": self.annotation_exposure,
            "derived_feature_exposure": list(self.derived_feature_exposure),
            "model_lineage": list(self.model_lineage),
            "eligibility_blockers": ["exposure_recorded"]
            + (["quarantined"] if self.quarantined else []),
        }


@dataclass(frozen=True)
class QuarantineEntry:
    sequence_id: str
    category: str
    reason: str
    related_sequence_ids: tuple[str, ...]
    source_records: tuple[str, ...]
    frame_evidence: str
    disposition: str
    propagated_to: tuple[str, ...] = ()
    gaps: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.source_records:
            raise ValueError("a quarantine entry must cite at least one source record")
        if not self.reason.strip():
            raise ValueError("a quarantine entry must state a reason")

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence_id": self.sequence_id,
            "category": self.category,
            "reason": self.reason,
            "related_sequence_ids": list(self.related_sequence_ids),
            "source_records": list(self.source_records),
            "frame_evidence": self.frame_evidence,
            "disposition": self.disposition,
            "propagated_to": list(self.propagated_to),
            "gaps": list(self.gaps),
        }


class QuarantineRegistry:
    """Append-only set of sequences barred from future manifests."""

    def __init__(self, entries: Iterable[QuarantineEntry] = ()) -> None:
        self._entries: dict[str, QuarantineEntry] = {}
        for entry in entries:
            self.add(entry)

    def add(self, entry: QuarantineEntry) -> None:
        if entry.sequence_id in self._entries:
            raise ValueError(f"sequence {entry.sequence_id} is already quarantined")
        self._entries[entry.sequence_id] = entry

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, sequence_id: object) -> bool:
        return sequence_id in self._entries

    @property
    def sequence_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))

    def get(self, sequence_id: str) -> QuarantineEntry:
        return self._entries[sequence_id]

    def is_quarantined(self, sequence_id: str) -> bool:
        return sequence_id in self._entries

    def require_clear(self, sequence_ids: Iterable[str], *, purpose: str) -> None:
        """Raise if any proposed sequence is quarantined.

        ``purpose`` is required so the failure message names the manifest that
        would have reintroduced the sequence. An exception must be recorded as a
        new, explicitly versioned instrument; this method offers no override.
        """
        proposed = set(sequence_ids)
        blocked = sorted(proposed & set(self._entries))
        if blocked:
            raise PermissionError(
                f"{purpose}: quarantined sequence(s) {blocked} may not be reintroduced; "
                "a versioned written exception is required"
            )

    def to_dict(self) -> dict[str, Any]:
        entries = [self._entries[key].to_dict() for key in sorted(self._entries)]
        return {
            "schema": QUARANTINE_SCHEMA,
            "entries": entries,
            "entry_count": len(entries),
            "root_sha256": sha256_json(entries),
        }


def confirmatory_eligibility(
    *,
    exposure_recorded: bool,
    quarantined: bool,
    near_duplicate_audit_passed: bool,
    holdout_authorization_recorded: bool,
) -> tuple[bool, tuple[str, ...]]:
    """Fail-closed eligibility for a confirmatory holdout sequence.

    Returns ``(eligible, blockers)``. Eligibility requires all four conditions;
    a missing condition is reported by name rather than silently assumed.
    """
    blockers: list[str] = []
    if exposure_recorded:
        blockers.append("exposure_recorded")
    if quarantined:
        blockers.append("quarantined")
    if not near_duplicate_audit_passed:
        blockers.append("near_duplicate_audit_not_passed")
    if not holdout_authorization_recorded:
        blockers.append("holdout_authorization_not_recorded")
    return (not blockers, tuple(blockers))


def build_classification(
    exposures: Sequence[SequenceExposure],
    *,
    registry: QuarantineRegistry | None = None,
    source_ledger_sha256: str,
    generated_at_utc: str,
) -> dict[str, Any]:
    """Build the content-addressed classification artifact.

    ``generated_at_utc`` is recorded outside the content root so the root stays
    reproducible from the input records.
    """
    registry = registry or QuarantineRegistry()
    records = []
    seen: set[str] = set()
    for exposure in sorted(exposures, key=lambda e: (e.category, e.sequence_id)):
        if exposure.sequence_id in seen:
            raise ValueError(f"duplicate sequence {exposure.sequence_id}")
        seen.add(exposure.sequence_id)
        record = exposure.to_dict()
        record["quarantined"] = registry.is_quarantined(exposure.sequence_id)
        if record["quarantined"]:
            blockers = list(record["eligibility_blockers"])
            if "quarantined" not in blockers:
                blockers.append("quarantined")
            record["eligibility_blockers"] = blockers
        records.append(record)

    counts = {
        "total_sequences": len(records),
        DEVELOPMENT_EXPLORATORY: len(records),
        CONFIRMATORY_ELIGIBLE: 0,
        "quarantined_sequences": sum(1 for r in records if r["quarantined"]),
    }
    body = {
        "schema": SCHEMA,
        "source_ledger_sha256": source_ledger_sha256,
        "quarantine_root_sha256": registry.to_dict()["root_sha256"],
        "counts": counts,
        "categories": sorted({r["category"] for r in records}),
        "sequences": records,
    }
    return {
        **body,
        "generated_at_utc": generated_at_utc,
        "root_sha256": sha256_json(body),
    }


def verify_classification(payload: Mapping[str, Any]) -> None:
    """Recompute the content root and reject a modified artifact."""
    body = {k: v for k, v in payload.items() if k not in {"root_sha256", "generated_at_utc"}}
    expected = sha256_json(body)
    if payload.get("root_sha256") != expected:
        raise ValueError("exposure classification root does not match its content")
    sequences = payload["sequences"]
    if len(sequences) != payload["counts"]["total_sequences"]:
        raise ValueError("sequence count does not match record count")
    if any(s["classification"] != DEVELOPMENT_EXPLORATORY for s in sequences):
        raise ValueError("an exposed sequence may not be classified confirmatory-eligible")
