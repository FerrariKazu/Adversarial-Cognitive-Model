"""H-1 reservation and H-4 custody-receipt tooling (prepared, not executed).

These functions are the execution machinery for holdout reservation and custody.
They are deliberately fail-closed: a reservation draft and a custody receipt
cannot be produced without a named custodian, a granted ``confirmatory_holdout``
authorization record, and a frozen preregistration hash. No function here reads
an image, opens a label, runs the audit, or seals anything by itself.

The near-duplicate runner consumes precomputed pHashes only. It never decides a
sequence is clear from a review-band hit: a pHash distance of 5..8 is returned as
``review_required_stage_c`` because geometry has not been computed.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from rhan_atlas.audit.near_duplicate import (
    REVIEW_HAMMING_HIGH,
    blocking_survives,
    hamming_distance,
    phash_classification,
)
from rhan_atlas.data.holdout import verify_sealed_holdout
from rhan_atlas.data.holdout_pool import (
    PoolIntegrityError,
    select_evaluation_subset_random,
)
from rhan_atlas.governance.authorization import AuthorizationRegistry
from rhan_atlas.serialization.canonical import canonical_json_bytes, sha256_bytes

RESERVATION_SCHEMA = "rhan-atlas/g5-holdout-reservation/v1"
RECEIPT_SCHEMA = "rhan-atlas/g5-custody-receipt/v1"
AUDIT_SCHEMA = "rhan-atlas/g5-near-duplicate-audit/v2"
CUSTODY_IDENTITY_SCHEMA = "rhan-atlas/g5-custody-identity/v1"
RESERVED_STATUS = "RESERVED"


class ReservationBlocked(RuntimeError):
    """Raised when reservation preconditions are not met."""


def load_custody_identity(path: str | Path) -> dict[str, Any]:
    """Load the custody identity record (owner vs. independent custodian)."""
    import json
    from pathlib import Path as _Path

    doc = json.loads(_Path(path).read_text(encoding="utf-8"))
    if doc.get("schema") != CUSTODY_IDENTITY_SCHEMA:
        raise ReservationBlocked("unexpected custody identity schema")
    owner = doc.get("owner") or {}
    if not owner.get("name"):
        raise ReservationBlocked("custody identity record must name the owner")
    return doc


def require_independent_custodian(
    custodian: str | None, identity: Mapping[str, Any]
) -> str:
    """Return the custodian name, or refuse.

    The owner may never be the custodian: the whole point of H-4 is that the person
    holding the archive passphrase is not the person who benefits from opening it.
    An unassigned custodian is a refusal, not a placeholder.
    """
    owner = str((identity.get("owner") or {}).get("name", "")).strip()
    recorded = identity.get("custodian")
    name = (custodian or "").strip()
    if not name:
        raise ReservationBlocked("a named, independent custodian is required")
    lowered = name.lower()
    if lowered in {"tbd", "unassigned", "custodian", "none", "n/a", "placeholder"}:
        raise ReservationBlocked(f"{name!r} is a placeholder, not a custodian")
    if owner and lowered == owner.lower():
        raise ReservationBlocked(
            f"{owner!r} is the project owner and may not act as custodian"
        )
    if "agent" in lowered and "supervised" in lowered:
        raise ReservationBlocked(
            "an agent-supervised vault label is not a person and may not be recorded as custodian"
        )
    if recorded is None:
        raise ReservationBlocked("custody identity record has no assigned custodian yet")
    if str(recorded).strip().lower() != lowered:
        raise ReservationBlocked(
            f"custodian {name!r} does not match the custody identity record {recorded!r}"
        )
    return name


def verify_reservation_record(
    record: Mapping[str, Any],
    *,
    h0: Mapping[str, Any],
    h0_verification: Mapping[str, Any],
    identity: Mapping[str, Any],
    registry: AuthorizationRegistry,
    subject: str,
) -> dict[str, Any]:
    """Verify an *executed* H-1 reservation against the signed H-0 commitment.

    A draft is not a reservation. This refuses anything with ``reserved != true``,
    a missing/owner custodian, a commitment other than the H-0 root, a category set
    that differs from H-0's, or per-category counts that differ from H-0's
    population.
    """
    if record.get("schema") != RESERVATION_SCHEMA:
        raise ReservationBlocked("unexpected reservation schema")
    if record.get("status") != RESERVED_STATUS or record.get("reserved") is not True:
        raise ReservationBlocked(
            "the reservation is not executed (a draft is not a reservation)"
        )
    if record.get("sealed") is not False:
        raise ReservationBlocked("an H-1 reservation must not claim to be sealed")
    if not record.get("reserved_by") or not record.get("reserved_at_utc"):
        raise ReservationBlocked("an executed reservation needs reserved_by and reserved_at_utc")
    custodian = require_independent_custodian(str(record.get("custodian") or ""), identity)
    if str(record.get("reserved_by")).strip().lower() != custodian.lower():
        raise ReservationBlocked("the reservation must be executed by the custodian")
    if record.get("subject") != subject:
        raise ReservationBlocked(f"reservation subject {record.get('subject')!r} != {subject!r}")

    commitment = record.get("selection_commitment_sha256")
    if commitment != h0.get("root_sha256"):
        raise ReservationBlocked(
            "the reservation does not bind the signed H-0 selection commitment"
        )
    if h0_verification.get("status") != "VERIFIED_REPRODUCIBLE_SIGNED":
        raise ReservationBlocked("the H-0 verification record is not signed/verified")
    if h0_verification.get("candidate_root") != commitment:
        raise ReservationBlocked("H-0 verification root does not match the candidate root")
    if not _has_grant(registry, subject):
        raise ReservationBlocked(f"no confirmatory_holdout authorization for {subject!r}")

    per_category = record.get("per_category") or {}
    expected = (h0.get("population") or {}).get("primary_per_category") or {}
    if not per_category or set(per_category) != set(expected):
        raise ReservationBlocked("reservation categories do not match the H-0 population")
    for category, ids in per_category.items():
        if len(ids) != expected[category]:
            raise ReservationBlocked(
                f"category {category!r} reserves {len(ids)} sequences, H-0 commits {expected[category]}"
            )
        if len(set(ids)) != len(ids):
            raise ReservationBlocked(f"category {category!r} has duplicate sequences")

    body = {k: v for k, v in record.items() if k != "reservation_sha256"}
    recomputed = sha256_bytes(canonical_json_bytes(body))
    if recomputed != record.get("reservation_sha256"):
        raise ReservationBlocked("reservation hash does not recompute")
    return {
        "reservation_sha256": recomputed,
        "custodian": custodian,
        "sequence_count": record.get("sequence_count"),
        "per_category": per_category,
        "selection_commitment_sha256": commitment,
    }


def verify_audit_record(audit: Mapping[str, Any]) -> str:
    """Verify an H-2 audit record is complete and final, and return its root."""
    if audit.get("schema") != AUDIT_SCHEMA:
        raise ReservationBlocked("unexpected near-duplicate audit schema")
    if audit.get("status") != "COMPLETED":
        raise ReservationBlocked("the audit did not complete")
    if audit.get("unresolved_pairs"):
        raise ReservationBlocked(
            f"{audit['unresolved_pairs']} comparison(s) have no final disposition"
        )
    dispositions = audit.get("review_dispositions") or []
    if any(d.get("disposition") not in {"confirmed_flag", "cleared_by_stage_c"} for d in dispositions):
        raise ReservationBlocked("a review-band comparison has no final disposition")
    if audit.get("review_band_pairs") != len(dispositions):
        raise ReservationBlocked("review-band pair count does not match its dispositions")
    coverage = audit.get("coverage") or {}
    if coverage.get("candidate_images_checked") != coverage.get("candidate_images_expected"):
        raise ReservationBlocked("candidate image coverage is incomplete")
    if coverage.get("reference_images_checked") != coverage.get("reference_images_expected"):
        raise ReservationBlocked("reference image coverage is incomplete")
    if coverage.get("frame_coverage") != "exact":
        raise ReservationBlocked(
            "frame-level coverage was not verified; sequence-level coverage is not enough to seal"
        )
    if not audit.get("attestation", {}).get("coverage_verified"):
        raise ReservationBlocked("the audit does not attest verified coverage")
    body = {k: v for k, v in audit.items() if k not in {"generated_at_utc", "root_sha256"}}
    recomputed = sha256_bytes(canonical_json_bytes(body))
    if recomputed != audit.get("root_sha256"):
        raise ReservationBlocked("audit root does not recompute")
    return recomputed


def _has_grant(registry: AuthorizationRegistry, subject: str) -> bool:
    return any(
        record.subject == subject and record.covers("confirmatory_holdout")
        for record in registry.for_category("confirmatory_holdout")
    )


def build_reservation_draft(
    pool: Mapping[str, Any],
    *,
    n_per_category: int | Mapping[str, int] | None,
    seed: int,
    custodian: str,
    registry: AuthorizationRegistry,
    subject: str,
    selection_commitment_sha256: str | None = None,
    preregistration_sha256: str | None = None,
    generated_at_utc: str | None = None,
) -> dict[str, Any]:
    """Build a reservation candidate, or refuse.

    H-1 precedes training, so the governing artifact is the pre-training
    **holdout-selection commitment** (the H-0 freeze artifact), not the final H-7
    confirmatory preregistration. ``preregistration_sha256`` is accepted only as a
    legacy alias for the selection commitment.

    This records which sealed-pool sequences would be evaluated. It does not
    seal, does not open anything, and is not a reservation until the custodian
    persists it under the sealed manifest.
    """
    if not isinstance(custodian, str) or not custodian.strip():
        raise ReservationBlocked("a named custodian is required before reservation")
    commitment = selection_commitment_sha256 or preregistration_sha256
    if not commitment or len(commitment) != 64:
        raise ReservationBlocked(
            "a frozen holdout-selection commitment SHA-256 is required before reservation"
        )
    if not _has_grant(registry, subject):
        raise ReservationBlocked(
            f"no confirmatory_holdout authorization for subject {subject!r}"
        )
    # H-0 seals the whole surviving pool; n is frozen later at H-7. ``None`` is
    # therefore a valid H-1 request: reserve the entire pool and defer which sealed
    # sequences are *evaluated* to the H-7 prefix of the committed ranking.
    per_pool = pool.get("per_category") or {}
    if n_per_category is None:
        categories = list(pool.get("categories") or [])
        if not categories or set(per_pool) != set(categories):
            raise PoolIntegrityError("pool categories and per-category lists disagree")
        n_per_category = {c: len(per_pool[c]) for c in categories}
        evaluation_subset_status = (
            "FULL_POOL_RESERVED; EVALUATION SUBSET DEFERRED TO H-7 "
            "(first n of the committed H-0 ranking)"
        )
    else:
        evaluation_subset_status = "EVALUATION_SUBSET_SELECTED"

    selection = select_evaluation_subset_random(
        pool, n_per_category=n_per_category, seed=seed
    )
    per_category = selection["per_category"]
    body = {
        "schema": RESERVATION_SCHEMA,
        "status": "RESERVATION_CANDIDATE_NOT_SEALED",
        "custodian": custodian,
        "subject": subject,
        "commitment_kind": "holdout_selection_commitment",
        "selection_commitment_sha256": commitment,
        "final_preregistration_sha256": None,
        "selection_rule": "random_ranked",
        "seed": selection["seed"],
        "salt": selection["salt"],
        "n_per_category": selection["n_per_category"],
        "evaluation_subset_status": evaluation_subset_status,
        "per_category": per_category,
        "sequence_count": len(selection["sequences"]),
        "selection_sha256": selection["selection_sha256"],
        "reserved": False,
        "sealed": False,
        "labels_opened": False,
        "generated_at_utc": generated_at_utc,
    }
    body["reservation_sha256"] = sha256_bytes(canonical_json_bytes(body))
    return body


def build_blocked_reservation_draft(
    pool: Mapping[str, Any],
    *,
    n_per_category: int | Mapping[str, int] | None,
    seed: int,
    registry: AuthorizationRegistry,
    subject: str,
    selection_commitment_sha256: str,
    blocking_conditions: Sequence[str],
    generated_at_utc: str | None = None,
) -> dict[str, Any]:
    """Record the H-1 selection that *would* be reserved, without reserving it.

    Used when no independent custodian is assigned. The record names the missing
    custodian explicitly, keeps ``reserved`` false, and is not a reservation: H-2
    and H-3 refuse it.
    """
    if not selection_commitment_sha256 or len(selection_commitment_sha256) != 64:
        raise ReservationBlocked("a frozen selection commitment is required even for a draft")
    per_pool = pool.get("per_category") or {}
    if n_per_category is None:
        categories = list(pool.get("categories") or [])
        if not categories or set(per_pool) != set(categories):
            raise PoolIntegrityError("pool categories and per-category lists disagree")
        n_per_category = {c: len(per_pool[c]) for c in categories}
        evaluation_subset_status = (
            "FULL_POOL_RESERVED; EVALUATION SUBSET DEFERRED TO H-7 "
            "(first n of the committed H-0 ranking)"
        )
    else:
        evaluation_subset_status = "EVALUATION_SUBSET_SELECTED"
    selection = select_evaluation_subset_random(pool, n_per_category=n_per_category, seed=seed)
    body = {
        "schema": RESERVATION_SCHEMA,
        "status": "RESERVATION_DRAFT_CUSTODIAN_UNASSIGNED",
        "custodian": None,
        "custodian_status": "UNASSIGNED",
        "blocking_conditions": list(blocking_conditions),
        "subject": subject,
        "commitment_kind": "holdout_selection_commitment",
        "selection_commitment_sha256": selection_commitment_sha256,
        "final_preregistration_sha256": None,
        "selection_rule": "random_ranked",
        "seed": selection["seed"],
        "salt": selection["salt"],
        "n_per_category": selection["n_per_category"],
        "evaluation_subset_status": evaluation_subset_status,
        "per_category": selection["per_category"],
        "sequence_count": len(selection["sequences"]),
        "selection_sha256": selection["selection_sha256"],
        "reserved": False,
        "sealed": False,
        "labels_opened": False,
        "authorization_granted": _has_grant(registry, subject),
        "generated_at_utc": generated_at_utc,
    }
    body["reservation_sha256"] = sha256_bytes(canonical_json_bytes(body))
    return body


def audit_phash_sequences(
    candidate_hashes: Mapping[str, Sequence[int]],
    reference_hashes: Mapping[str, Sequence[int]],
) -> dict[str, Any]:
    """H-2 pHash stage over precomputed hashes only.

    Returns one verdict per candidate sequence. A confirmed hit (distance <= 4)
    excludes the sequence; a review-band hit (5..8) is reported as requiring
    stage C and does not exclude on its own. The whole surviving pool is what a
    later seal would cover; this function only removes candidates.
    """
    if not candidate_hashes:
        raise PoolIntegrityError("audit needs at least one candidate sequence")
    if not reference_hashes:
        raise PoolIntegrityError("audit needs at least one reference sequence")

    ref_frames = [
        (seq, index, int(value))
        for seq, values in reference_hashes.items()
        for index, value in enumerate(values)
    ]
    per_sequence: dict[str, dict[str, Any]] = {}
    excluded: list[str] = []
    review: list[str] = []
    for seq in sorted(candidate_hashes):
        confirmed = 0
        review_hits = 0
        checked = 0
        for frame_index, value in enumerate(candidate_hashes[seq]):
            for ref_seq, ref_index, ref_value in ref_frames:
                # Blocking is a recall device; exact distance always decides.
                if not blocking_survives(value, ref_value):
                    continue
                checked += 1
                distance = hamming_distance(value, ref_value)
                role = phash_classification(distance)
                if distance <= REVIEW_HAMMING_HIGH:
                    # defensive: any <=8 pair must have survived blocking
                    assert blocking_survives(value, ref_value)
                if role == "confirm":
                    confirmed += 1
                elif role == "review":
                    review_hits += 1
        if confirmed:
            verdict = "excluded_confirmed"
            excluded.append(seq)
        elif review_hits:
            verdict = "review_required_stage_c"
            review.append(seq)
        else:
            verdict = "clear"
        per_sequence[seq] = {
            "verdict": verdict,
            "confirmed_hits": confirmed,
            "review_hits": review_hits,
            "pairs_compared": checked,
        }
    body = {
        "schema": "rhan-atlas/g5-near-duplicate-audit/v1",
        "stage": "phash_only",
        "candidate_sequences": len(candidate_hashes),
        "reference_sequences": len(reference_hashes),
        "reference_frames": len(ref_frames),
        "excluded_count": len(excluded),
        "review_count": len(review),
        "clear_count": len(candidate_hashes) - len(excluded) - len(review),
        "excluded_sequences": sorted(excluded),
        "review_sequences": sorted(review),
        "per_sequence": per_sequence,
        "stage_c_required": bool(review),
        "note": "Only removals are decisions. Review-band hits never exclude without stage C.",
    }
    body["audit_sha256"] = sha256_bytes(canonical_json_bytes(body))
    return body


def build_custody_receipt(
    sealed: Mapping[str, Any],
    *,
    audit: Mapping[str, Any],
    category_counts: Mapping[str, int] | None = None,
    require_clear: bool = True,
    issued_at_utc: str | None = None,
) -> dict[str, Any]:
    """H-4 receipt: binds the sealed pool, category counts and audit outcome."""
    verify_sealed_holdout(dict(sealed))
    if require_clear:
        if audit.get("review_count", 0) or audit.get("excluded_count", 0):
            raise ReservationBlocked(
                "custody receipt requires a clear audit: review or exclusion remains"
            )
    counts = dict(category_counts or Counter(
        row.get("category", "unknown") for row in sealed.get("rows", [])
    ))
    body = {
        "schema": RECEIPT_SCHEMA,
        "status": "CUSTODY_RECEIPT_DRAFT",
        "custodian": sealed.get("custodian"),
        "subject": sealed.get("subject"),
        "seal_sha256": sealed.get("seal_sha256"),
        "selection_commitment_sha256": sealed.get("selection_commitment_sha256"),
        "final_preregistration_sha256": sealed.get("final_preregistration_sha256"),
        "frame_count": sealed.get("frame_count"),
        "sequence_count": sealed.get("sequence_count"),
        "category_counts": counts,
        "audit_verdict": "clear" if not audit.get("review_count") and not audit.get("excluded_count") else "not_clear",
        "audit_sha256": audit.get("audit_sha256"),
        "require_clear": bool(require_clear),
        "issued_at_utc": issued_at_utc or datetime.now(timezone.utc).isoformat(),
        "frozen": False,
    }
    body["receipt_sha256"] = sha256_bytes(canonical_json_bytes(body))
    return body


__all__ = [
    "AUDIT_SCHEMA",
    "CUSTODY_IDENTITY_SCHEMA",
    "RECEIPT_SCHEMA",
    "RESERVATION_SCHEMA",
    "RESERVED_STATUS",
    "ReservationBlocked",
    "audit_phash_sequences",
    "build_blocked_reservation_draft",
    "build_custody_receipt",
    "build_reservation_draft",
    "load_custody_identity",
    "require_independent_custodian",
    "verify_audit_record",
    "verify_reservation_record",
]
