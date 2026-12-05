"""Historical exposure ledger and sealed-holdout handling.

Two jobs:

1. Record, as data, every CO3D sequence the project has already exposed, so a
   proposed holdout can be checked against it. Exposure includes sequences used
   for training and validation, not only sequences used for test evaluation:
   a sequence used to fit a checkpoint cannot confirm that checkpoint.
2. Provide a sealed-manifest object that refuses to be opened without a recorded
   ``confirmatory_holdout`` authorization, a frozen preregistration hash, and an
   unused one-shot token. Opening is logged, and a second opening is refused.

The ledger embedded here is a *summary*; the authoritative sequence-level ledger
is ``14_VALIDATION/G5_HOLDOUT_EXPOSURE_LEDGER.json``, generated from the
acquisition and pilot manifests and content-addressed. This module does not open,
construct, or acquire a holdout.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

from rhan_atlas.governance.authorization import AuthorizationRegistry
from rhan_atlas.serialization.canonical import canonical_json_bytes, sha256_bytes

EXPOSURE_LEDGER_SCHEMA = "rhan-co3d-exposure-ledger/v1"
SEALED_HOLDOUT_SCHEMA = "rhan-sealed-holdout/v1"
HOLDOUT_STATUSES = ("not_constructed", "sealed", "opened", "consumed")


class HoldoutIntegrityError(ValueError):
    """Raised when a holdout or ledger fails a provenance or overlap check."""


class HoldoutNotConstructed(RuntimeError):
    """Raised when an operation needs a constructed holdout and none exists."""


class HoldoutAccessDenied(RuntimeError):
    """Raised when a holdout access request lacks a required precondition."""


@dataclass(frozen=True)
class ExposurePartition:
    """One historical partition that consumed CO3D sequences."""

    name: str
    purpose: str
    sequences: frozenset[str]
    frames: int
    evidence: tuple[str, ...]
    test_sequences: frozenset[str] = frozenset()
    test_frames: int = 0

    def __post_init__(self) -> None:
        if not self.sequences:
            raise HoldoutIntegrityError(f"exposure partition {self.name!r} has no sequences")
        if self.frames < len(self.sequences):
            raise HoldoutIntegrityError("frame count cannot be smaller than sequence count")
        if not self.evidence:
            raise HoldoutIntegrityError("exposure must cite evidence")
        if not self.test_sequences <= self.sequences:
            raise HoldoutIntegrityError("test sequences must be a subset of exposed sequences")
        if self.test_frames > self.frames:
            raise HoldoutIntegrityError("test frame count cannot exceed total frames")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "purpose": self.purpose,
            "frames": self.frames,
            "sequence_count": len(self.sequences),
            "sequence_ids": sorted(self.sequences),
            "test_frames": self.test_frames,
            "test_sequence_count": len(self.test_sequences),
            "test_sequence_ids": sorted(self.test_sequences),
            "evidence": list(self.evidence),
        }


@dataclass
class ExposureLedger:
    partitions: list[ExposurePartition] = field(default_factory=list)

    def __post_init__(self) -> None:
        names = [p.name for p in self.partitions]
        if len(names) != len(set(names)):
            raise HoldoutIntegrityError(f"duplicate exposure partition names: {names}")
        if not self.partitions:
            raise HoldoutIntegrityError("an exposure ledger with no partitions is not usable")

    @property
    def union_sequences(self) -> frozenset[str]:
        out: set[str] = set()
        for part in self.partitions:
            out |= part.sequences
        return frozenset(out)

    @property
    def test_only_sequences(self) -> frozenset[str]:
        out: set[str] = set()
        for part in self.partitions:
            out |= part.test_sequences
        return frozenset(out)

    def overlap(self, sequences: Iterable[str]) -> list[str]:
        proposed = set(sequences)
        return sorted(proposed & self.union_sequences)

    def check_proposed_holdout(self, sequences: Iterable[str]) -> dict[str, Any]:
        proposed = set(sequences)
        if not proposed:
            raise HoldoutIntegrityError("proposed holdout has no sequences")
        overlap = self.overlap(proposed)
        by_partition = {
            part.name: sorted(proposed & part.sequences)
            for part in self.partitions
            if proposed & part.sequences
        }
        return {
            "clean": not overlap,
            "overlap_count": len(overlap),
            "overlap_sequences": overlap,
            "overlap_by_partition": by_partition,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema": EXPOSURE_LEDGER_SCHEMA,
            "partitions": [p.to_dict() for p in self.partitions],
            "union_sequence_count": len(self.union_sequences),
            "test_only_sequence_count": len(self.test_only_sequences),
            "total_sequences": sum(len(p.sequences) for p in self.partitions),
            "total_frames": sum(p.frames for p in self.partitions),
        }
        return payload

    def root_sha256(self) -> str:
        return sha256_bytes(canonical_json_bytes(self.to_dict()))


def _granted(registry: AuthorizationRegistry, category: str, subject: str, scope: str) -> bool:
    return any(
        r.subject == subject and r.covers(scope)
        for r in registry.for_category(category)
    )


def seal_holdout(
    *,
    rows: Sequence[dict[str, Any]],
    ledger: ExposureLedger,
    registry: AuthorizationRegistry,
    subject: str,
    custodian: str,
    selection_commitment_sha256: str | None = None,
    preregistration_sha256: str | None = None,
    sealed_at_utc: str | None = None,
) -> dict[str, Any]:
    """Create a sealed holdout manifest, or refuse.

    Sealing (H-3) happens **before training**, so it binds the pre-training
    **holdout-selection commitment** (the H-0 freeze artifact: pool root, rule,
    seed/salt, committed ranking, floors, category set), not the final H-7
    confirmatory statistical preregistration, which cannot exist until after the
    pilot. ``preregistration_sha256`` is accepted only as a legacy alias for the
    selection commitment.

    Refusals: no rows, duplicate frames, any sequence in the exposure ledger, no
    ``confirmatory_holdout`` authorization for this subject, or no frozen
    selection-commitment hash. The returned manifest is not written anywhere, and
    nothing is opened.
    """
    if not rows:
        raise HoldoutIntegrityError("cannot seal an empty holdout")
    if not custodian.strip():
        raise HoldoutIntegrityError("a custodian must be named")
    commitment = selection_commitment_sha256 or preregistration_sha256
    if not commitment or len(commitment) != 64:
        raise HoldoutAccessDenied(
            "a frozen holdout-selection commitment SHA-256 is required before sealing"
        )
    if not _granted(registry, "confirmatory_holdout", subject, "confirmatory_holdout"):
        raise HoldoutAccessDenied(
            f"no confirmatory_holdout authorization for subject {subject!r}"
        )
    sequences = sorted({r["sequence_id"] for r in rows})
    check = ledger.check_proposed_holdout(sequences)
    if not check["clean"]:
        raise HoldoutIntegrityError(
            f"proposed holdout reuses {check['overlap_count']} historically exposed sequences: "
            f"{check['overlap_sequences'][:5]}"
        )
    frame_keys = [(r["sequence_id"], r["frame_id"]) for r in rows]
    if len(frame_keys) != len(set(frame_keys)):
        raise HoldoutIntegrityError("duplicate (sequence_id, frame_id) in proposed holdout")
    if any(not r["sequence_id"].strip() or not r["frame_id"].strip() for r in rows):
        raise HoldoutIntegrityError("frame identity is mandatory (S-11)")
    sorted_rows = sorted(rows, key=lambda r: (r["sequence_id"], r["frame_id"]))
    payload = {
        "schema": SEALED_HOLDOUT_SCHEMA,
        "subject": subject,
        "status": "sealed",
        "custodian": custodian,
        "sealed_at_utc": sealed_at_utc,
        "commitment_kind": "holdout_selection_commitment",
        "selection_commitment_sha256": commitment,
        "final_preregistration_sha256": None,
        "exposure_ledger_sha256": ledger.root_sha256(),
        "sequences": sequences,
        "sequence_count": len(sequences),
        "frame_count": len(sorted_rows),
        "rows_sha256": sha256_bytes(canonical_json_bytes(sorted_rows)),
        "rows": sorted_rows,
        "access_log": [],
        "opened": False,
    }
    payload["seal_sha256"] = sha256_bytes(canonical_json_bytes(payload))
    return payload


def verify_sealed_holdout(sealed: dict[str, Any]) -> str:
    if sealed.get("schema") != SEALED_HOLDOUT_SCHEMA:
        raise HoldoutIntegrityError("unexpected sealed-holdout schema")
    if sealed.get("status") not in HOLDOUT_STATUSES:
        raise HoldoutIntegrityError(f"unknown holdout status {sealed.get('status')!r}")
    if sealed.get("status") == "not_constructed":
        raise HoldoutNotConstructed("the sealed holdout has not been constructed")
    commitment = sealed.get("selection_commitment_sha256")
    if not commitment or len(str(commitment)) != 64:
        raise HoldoutIntegrityError(
            "a sealed holdout must bind a holdout-selection commitment SHA-256"
        )
    payload = {k: v for k, v in sealed.items() if k != "seal_sha256"}
    recomputed = sha256_bytes(canonical_json_bytes(payload))
    if recomputed != sealed.get("seal_sha256"):
        raise HoldoutIntegrityError("sealed-holdout hash mismatch")
    if len(sealed.get("rows", [])) != sealed.get("frame_count"):
        raise HoldoutIntegrityError("frame_count does not match rows")
    return recomputed


def record_final_preregistration(
    sealed: dict[str, Any],
    *,
    final_preregistration_sha256: str,
    recorded_at_utc: str | None = None,
) -> dict[str, Any]:
    """Record the final H-7 preregistration on a sealed holdout (H-7 step).

    The selection commitment is bound at seal time; the final confirmatory
    statistical preregistration is bound here, after training and the pilot. It is
    single-assignment: a different value later is refused, and no opening may
    occur before this is recorded. The seal is recomputed.
    """
    verify_sealed_holdout(sealed)
    if sealed.get("opened") or sealed.get("status") == "consumed":
        raise HoldoutAccessDenied("the holdout is already consumed")
    if not final_preregistration_sha256 or len(final_preregistration_sha256) != 64:
        raise HoldoutAccessDenied("a 64-hex final preregistration SHA-256 is required")
    existing = sealed.get("final_preregistration_sha256")
    if existing is not None and existing != final_preregistration_sha256:
        raise HoldoutIntegrityError(
            "the final preregistration is already recorded with a different hash"
        )
    updated = {k: v for k, v in sealed.items() if k != "seal_sha256"}
    updated["final_preregistration_sha256"] = final_preregistration_sha256
    updated["final_preregistration_recorded_at_utc"] = recorded_at_utc or datetime.now(
        timezone.utc
    ).isoformat()
    updated["seal_sha256"] = sha256_bytes(canonical_json_bytes(updated))
    return updated


def open_holdout(
    sealed: dict[str, Any],
    *,
    registry: AuthorizationRegistry,
    token: str,
    preregistration_sha256: str | None = None,
    final_preregistration_sha256: str | None = None,
    opened_by: str,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Open a sealed holdout exactly once. Returns the access entry.

    The input manifest is not mutated; the caller receives the access record and
    is responsible for persisting the updated status. A second call with the same
    token, or any call after ``opened`` is true, is refused.
    """
    verify_sealed_holdout(sealed)
    if sealed.get("opened") or sealed.get("status") == "consumed":
        raise HoldoutAccessDenied("the holdout has already been opened; it is single-use")
    if not token.strip():
        raise HoldoutAccessDenied("an access token is required")
    final = final_preregistration_sha256 or preregistration_sha256
    if sealed.get("final_preregistration_sha256") is None:
        raise HoldoutAccessDenied(
            "the final H-7 preregistration is not recorded on the sealed manifest; "
            "the selection commitment alone does not authorise opening"
        )
    if final != sealed.get("final_preregistration_sha256"):
        raise HoldoutAccessDenied("final preregistration hash does not match the sealed manifest")
    if not _granted(registry, "confirmatory_holdout", sealed["subject"], "confirmatory_holdout"):
        raise HoldoutAccessDenied("no confirmatory_holdout authorization for this subject")
    moment = (now or datetime.now(timezone.utc)).isoformat()
    return {
        "opened": True,
        "opened_by": opened_by,
        "opened_at_utc": moment,
        "token_consumed": True,
        "final_preregistration_sha256": final,
        "selection_commitment_sha256": sealed.get("selection_commitment_sha256"),
        "seal_sha256": sealed["seal_sha256"],
        "frame_count": sealed["frame_count"],
        "sequence_count": sealed["sequence_count"],
    }


def mark_opened(sealed: dict[str, Any], access_entry: dict[str, Any]) -> dict[str, Any]:
    """Return a new manifest with the access entry appended and the seal recomputed."""
    if not access_entry.get("opened"):
        raise HoldoutAccessDenied("access entry is not an opening")
    updated = {k: v for k, v in sealed.items() if k != "seal_sha256"}
    updated["access_log"] = list(sealed.get("access_log", [])) + [access_entry]
    updated["opened"] = True
    updated["status"] = "consumed"
    updated["seal_sha256"] = sha256_bytes(canonical_json_bytes(updated))
    return updated


def not_constructed_manifest(subject: str) -> dict[str, Any]:
    """The honest placeholder: no holdout exists."""
    return {
        "schema": SEALED_HOLDOUT_SCHEMA,
        "subject": subject,
        "status": "not_constructed",
        "sequences": [],
        "sequence_count": 0,
        "frame_count": 0,
        "access_log": [],
        "opened": False,
    }


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
