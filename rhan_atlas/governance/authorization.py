"""Authorization records and blocker derivation for RHAN-ATLAS data use.

The purpose of this module is to make it impossible to *imply* an approval. A
capability is available only when a record explicitly says ``granted: true`` for
that category and subject, carries an approver, a date, a non-empty scope, and an
evidence reference. Missing, expired, denied, or vaguely-evidenced records are
reported as blockers.

Six categories are kept separate on purpose (Stage 4 requirement):

* ``data_use`` -- permission to use a dataset for the stated purpose
* ``annotation_acquisition`` -- permission to download annotation archives / masks
* ``model_training`` -- permission to train or fine-tune heads
* ``confirmatory_holdout`` -- permission to construct/access a sealed holdout
* ``dataset_licensing`` -- licence compliance for the dataset in use
* ``storage`` -- approved storage location and budget

A record never grants publication or upload rights unless it says so explicitly.

This module records and validates; it cannot grant anything.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from rhan_atlas.serialization.canonical import canonical_json_bytes, sha256_bytes

AUTHORIZATION_CATEGORIES = (
    "data_use",
    "annotation_acquisition",
    "model_training",
    "confirmatory_holdout",
    "dataset_licensing",
    "storage",
)

_FORBIDDEN_EVIDENCE_TOKENS = ("none", "n/a", "na", "tbd", "implied", "assumed", "verbal", "unknown")

# G5 decisions that are blocked on an authorization category, not on architecture.
# Identifiers follow ADR-016's owner-level cross-reference, not its internal
# section numbers:
#   D-01 banana admission (also depends on D-10 for its training condition)
#   D-10 head-training authorization
#   D-11 uCO3D as a future primary dataset (needs its own ADR as well)
#   D-14 confirmatory holdout source
# Mask/annotation acquisition is required by approved decision D-15 but has no
# owner-level decision identifier of its own; it is tracked as a category and
# must be granted before Stage 5 regardless of the decision table.
G5_DECISION_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "D-01": ("data_use", "dataset_licensing", "storage"),
    "D-10": ("model_training",),
    "D-11": ("data_use", "dataset_licensing"),
    "D-14": ("confirmatory_holdout", "data_use", "storage"),
}


@dataclass(frozen=True)
class AuthorizationRecord:
    """One explicit authorization record. Immutable by construction."""

    category: str
    subject: str
    granted: bool
    approver: str = ""
    approver_role: str = ""
    granted_at_utc: str = ""
    scope: tuple[str, ...] = ()
    restrictions: tuple[str, ...] = ()
    evidence_reference: str = ""
    expires_at_utc: str | None = None
    publication_authorized: bool = False
    upload_authorized: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        if self.category not in AUTHORIZATION_CATEGORIES:
            raise ValueError(
                f"unknown authorization category {self.category!r}; "
                f"expected one of {AUTHORIZATION_CATEGORIES}"
            )
        if not self.subject.strip():
            raise ValueError("subject is required")
        if not self.granted:
            # A denial or an absence may omit approver details, but any record
            # that is present must still be attributable.
            if not self.approver.strip() and not self.notes.strip():
                raise ValueError("a non-granted record needs an approver or a note")
            return
        if not self.approver.strip():
            raise ValueError("a granted record requires an approver")
        if not self.approver_role.strip():
            raise ValueError("a granted record requires an approver_role")
        if not self.scope:
            raise ValueError("a granted record requires a non-empty scope")
        if not self.evidence_reference.strip():
            raise ValueError("a granted record requires an evidence_reference")
        if self.evidence_reference.strip().lower() in _FORBIDDEN_EVIDENCE_TOKENS:
            raise ValueError("evidence_reference must identify actual evidence, not an assumption")
        if not self.granted_at_utc:
            raise ValueError("a granted record requires granted_at_utc")
        _parse_timestamp(self.granted_at_utc, "granted_at_utc")
        if self.expires_at_utc is not None:
            _parse_timestamp(self.expires_at_utc, "expires_at_utc")

    def status(self, now: datetime | None = None) -> str:
        if not self.granted:
            return "denied"
        if self.expires_at_utc is not None:
            moment = now or datetime.now(timezone.utc)
            if moment > _parse_timestamp(self.expires_at_utc, "expires_at_utc"):
                return "expired"
        return "granted"

    def covers(self, purpose: str) -> bool:
        """True only if the granted scope names ``purpose`` explicitly."""
        return self.status() == "granted" and purpose in self.scope

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def canonical_sha256(self) -> str:
        return sha256_bytes(canonical_json_bytes(self.to_dict()))


def _parse_timestamp(value: str, field_name: str) -> datetime:
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be ISO-8601: {value!r}") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{field_name} must carry a timezone")
    return parsed


@dataclass
class AuthorizationRegistry:
    """Collection of records with explicit blocker derivation."""

    records: list[AuthorizationRecord] = field(default_factory=list)

    def add(self, record: AuthorizationRecord) -> "AuthorizationRegistry":
        self.records.append(record)
        return self

    def for_category(self, category: str, *, now: datetime | None = None) -> list[AuthorizationRecord]:
        return [r for r in self.records if r.category == category and r.status(now) == "granted"]

    def category_status(self, category: str, *, now: datetime | None = None) -> str:
        """granted | denied | expired | not_recorded (for the category as a whole)."""
        if category not in AUTHORIZATION_CATEGORIES:
            raise ValueError(f"unknown authorization category {category!r}")
        records = [r for r in self.records if r.category == category]
        if not records:
            return "not_recorded"
        statuses = [r.status(now) for r in records]
        if "granted" in statuses:
            return "granted"
        if "expired" in statuses:
            return "expired"
        return "denied"

    def blockers(
        self, categories: Sequence[str], *, now: datetime | None = None
    ) -> list[dict[str, str]]:
        """Every category that is not currently granted, with its status."""
        out: list[dict[str, str]] = []
        for category in categories:
            status = self.category_status(category, now=now)
            if status != "granted":
                out.append({"category": category, "status": status})
        return out

    def has_scope(self, category: str, purpose: str, *, now: datetime | None = None) -> bool:
        return any(r.covers(purpose) for r in self.for_category(category, now=now))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "rhan-authorization-registry/v1",
            "records": [r.to_dict() for r in self.records],
            "category_status": {
                category: self.category_status(category) for category in AUTHORIZATION_CATEGORIES
            },
        }

    def canonical_sha256(self) -> str:
        return sha256_bytes(canonical_json_bytes(self.to_dict()))


def g5_authorization_report(
    registry: AuthorizationRegistry, *, now: datetime | None = None
) -> dict[str, Any]:
    """Per-decision authorization status for D-01, D-10, D-11 and D-14."""
    report: dict[str, Any] = {
        "schema": "rhan-g5-authorization-report/v1",
        "decisions": {},
        "all_satisfied": True,
        "notes": "An absent record is a blocker. This report never infers approval.",
    }
    for decision, categories in G5_DECISION_REQUIREMENTS.items():
        blockers = registry.blockers(categories, now=now)
        report["decisions"][decision] = {
            "required_categories": list(categories),
            "satisfied": not blockers,
            "blockers": blockers,
        }
        if blockers:
            report["all_satisfied"] = False
    return report


def load_registry(path: str | Path) -> AuthorizationRegistry:
    """Load records from a registry JSON file. Unknown fields are rejected."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    records = []
    for entry in payload.get("records", []):
        known = {f.name for f in dataclasses.fields(AuthorizationRecord)}
        unknown = set(entry) - known
        if unknown:
            raise ValueError(f"unknown authorization record fields: {sorted(unknown)}")
        normalised = dict(entry)
        for key in ("scope", "restrictions"):
            if key in normalised:
                normalised[key] = tuple(normalised[key])
        records.append(AuthorizationRecord(**normalised))
    return AuthorizationRegistry(records=records)


def save_registry(registry: AuthorizationRegistry, path: str | Path) -> str:
    """Write the registry as readable JSON and return the SHA-256 of the file bytes.

    The file hash is what the manifest records. The content-addressed identity of
    the registry payload is ``registry.canonical_sha256()`` (compact canonical
    JSON); the pretty-printed file and the canonical form hash differently by
    construction.
    """
    from rhan_atlas.serialization.canonical import atomic_write_json

    data = atomic_write_json(path, registry.to_dict(), pretty=True)
    return sha256_bytes(data)
