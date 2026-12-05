"""H-0 freeze candidate: the owner-approved D-14 selection rule, prepared for signature.

The owner approved OD-D14-1 … OD-D14-6 on 2026-11-29 (see
``G5_OWNER_DECISION_RECORD_2026-11-28.md``).  Those decisions fix the *design*:
a >= 3 protocol-listed frame primary floor, a >= 6 frame sensitivity population,
all ten categories, the many-view reserve excluded, unequal per-category counts,
and a stop condition.  They do not freeze H-0 itself.

This module prepares the exact artifact the owner signs to freeze H-0.  It does
**not** freeze anything: :func:`build_h0_freeze_candidate` returns
``frozen: False`` and :func:`verify_h0_freeze_candidate` refuses a payload that
claims to be frozen without a recorded owner signature.

What the artifact commits to
----------------------------
1. The two frame floors and the ten-category set.
2. The many-view reserve, recorded as excluded.
3. A deterministic **full ranking** of the surviving pool inside every category,
   computed from ``SHA-256(salt | seed | category | sequence_id)``.  Because the
   whole ranking is committed, the evaluation set for *any* future per-category
   ``n`` is already fixed: it is the first ``n`` of each category's ranking.  H-7
   later chooses ``n``; it cannot choose *which* sequences.
4. A reproducible ``ranking_sha256`` and content root.

Model independence
------------------
The ranking function takes only the pre-committed salt, the pre-committed seed,
the category name and the upstream sequence identifier.  No image, mask,
annotation, model output, pilot result or holdout outcome is an input.  The
artifact records the inputs consulted and the inputs excluded, and the tests
assert that changing an unrelated payload leaves the ranking unchanged and that
``select_evaluation_subset_random`` reproduces the committed prefix exactly.
"""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

from rhan_atlas.data.holdout_pool import (
    BINDING_CATEGORIES,
    PoolIntegrityError,
    verify_pool_manifest,
)
from rhan_atlas.serialization.canonical import canonical_json_bytes, sha256_bytes

H0_FREEZE_SCHEMA = "rhan-atlas/g5-h0-freeze-candidate/v1"
H0_FREEZE_ID = "h0-freeze-2026-11-29"
H0_STATUS = "FREEZE_CANDIDATE_PENDING_OWNER_SIGNATURE"

#: OD-D14-1 primary floor and OD-D14-2 sensitivity floor.
PRIMARY_FRAME_FLOOR = 3
SENSITIVITY_FRAME_FLOOR = 6

#: Pre-committed, arbitrary values.  They were fixed before any training, pilot
#: or holdout outcome and are not derived from performance.  Changing either is a
#: protocol deviation, not a tuning choice.
SELECTION_SALT = "h0-category-stratified-random-rank-v1"
SELECTION_SEED = 20261129

SELECTION_RULE = "sha256_random_rank_per_category"
SELECTION_ENCODING = 'SHA-256(salt + "|" + seed + "|" + category + "|" + sequence_id)'


class H0FreezeError(ValueError):
    """Raised when an H-0 freeze candidate is malformed or self-contradictory."""


def ranking_for_category(
    sequence_ids: Sequence[str], *, category: str, seed: int, salt: str
) -> list[str]:
    """Deterministic full ranking of one category's surviving pool."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise H0FreezeError("seed must be a non-negative integer")
    if not isinstance(salt, str) or not salt.strip():
        raise H0FreezeError("salt must be a non-empty string")
    ranked = sorted(
        sequence_ids,
        key=lambda sid: (
            hashlib.sha256(f"{salt}|{seed}|{category}|{sid}".encode("ascii")).hexdigest(),
            sid,
        ),
    )
    if len(ranked) != len(set(ranked)):
        raise H0FreezeError(f"category {category!r} contains duplicate sequence IDs")
    return ranked


def build_h0_freeze_candidate(
    pool_manifest: Mapping[str, Any],
    *,
    manyview_reserve: Sequence[str],
    seed: int = SELECTION_SEED,
    salt: str = SELECTION_SALT,
    n_status: str = "UNRESOLVED (H-7); the committed ranking fixes the order, not n",
    generated_at_utc: str | None = None,
) -> dict[str, Any]:
    """Assemble the exact H-0 artifact for owner signature (never a freeze)."""
    verify_pool_manifest(pool_manifest)
    pools = pool_manifest.get("pools") or {}
    for key in ("three_frame", "six_frame"):
        if key not in pools:
            raise H0FreezeError(
                f"pool manifest lacks the required {key!r} pool; rebuild it with the "
                "approved floors"
            )
    primary = pools["three_frame"]
    sensitivity = pools["six_frame"]

    category_set = tuple(primary.get("categories") or ())
    if category_set != tuple(BINDING_CATEGORIES):
        raise H0FreezeError("primary pool is not defined over the ten binding categories")

    per_category = primary.get("per_category") or {}
    if set(per_category) != set(category_set):
        raise H0FreezeError("primary pool per-category lists disagree with its categories")

    reserve = sorted({str(sid) for sid in manyview_reserve})
    leaked = sorted(set(reserve) & {sid for ids in per_category.values() for sid in ids})
    if leaked:
        raise H0FreezeError(
            f"many-view reserve sequences appear in the confirmatory pool: {leaked[:5]}"
        )

    ranking = {
        category: ranking_for_category(per_category[category], category=category, seed=seed, salt=salt)
        for category in category_set
    }
    ranking_body = {"rule": SELECTION_RULE, "salt": salt, "seed": seed, "per_category": ranking}
    ranking_sha256 = sha256_bytes(canonical_json_bytes(ranking_body))

    sensitivity_counts = {
        category: len(ids) for category, ids in (sensitivity.get("per_category") or {}).items()
    }
    primary_counts = {category: len(per_category[category]) for category in category_set}
    if set(sensitivity_counts) != set(category_set):
        raise H0FreezeError("sensitivity pool categories disagree with the primary pool")

    body = {
        "schema": H0_FREEZE_SCHEMA,
        "freeze_id": H0_FREEZE_ID,
        "status": H0_STATUS,
        "frozen": False,
        "owner_signature": None,
        "generated_at_utc": generated_at_utc,
        "decisions": {
            "OD-D14-1": {
                "decision": "primary eligibility floor",
                "value": f">= {PRIMARY_FRAME_FLOOR} protocol-listed frames",
                "pool_key": "three_frame",
            },
            "OD-D14-2": {
                "decision": "pre-declared sensitivity population",
                "value": f">= {SENSITIVITY_FRAME_FLOOR} protocol-listed frames",
                "pool_key": "six_frame",
            },
            "OD-D14-3": {
                "decision": "many-view reserve excluded from the confirmatory population",
                "reserve_sequence_ids": reserve,
                "reserve_count": len(reserve),
            },
            "OD-D14-4": {
                "decision": "retain all ten categories",
                "categories": list(category_set),
            },
            "OD-D14-5": {
                "decision": "unequal per-category counts permitted",
                "n_status": n_status,
            },
            "OD-D14-6": {
                "decision": "stop condition if capacity cannot reach preregistered power",
                "relax_margin": False,
                "relax_alpha": False,
                "drop_category": False,
                "admit_manyview": False,
            },
        },
        "population": {
            "split_source": primary.get("split_source"),
            "primary_frame_floor": PRIMARY_FRAME_FLOOR,
            "sensitivity_frame_floor": SENSITIVITY_FRAME_FLOOR,
            "primary_sequences": sum(primary_counts.values()),
            "sensitivity_sequences": sum(sensitivity_counts.values()),
            "primary_per_category": primary_counts,
            "sensitivity_per_category": sensitivity_counts,
            "binding_category": min(primary_counts, key=primary_counts.get) if primary_counts else None,
        },
        "selection": {
            "rule": SELECTION_RULE,
            "encoding": SELECTION_ENCODING,
            "salt": salt,
            "seed": seed,
            "salt_and_seed_status": "PRE-COMMITTED BEFORE TRAINING",
            "per_category_full_ranking": ranking,
            "ranking_sha256": ranking_sha256,
            "evaluation_set_rule": (
                "the evaluation set is the first n of each category's committed ranking; "
                "n is frozen at H-7 and may not reorder the ranking"
            ),
        },
        "sealing_scope": (
            "the whole surviving pool is sealed; the committed ranking only determines which "
            "sealed sequences are evaluated once n is frozen"
        ),
        "model_independence": {
            "inputs_consulted": [
                "upstream CO3D v2 few-view test set lists",
                "inventory metadata columns (category, sequence id, split, frame counts)",
                "sequence exposure classification",
                "quarantine registry",
                "pre-committed seed and salt",
                "owner-approved OD-D14-1..6",
            ],
            "inputs_excluded": [
                "images",
                "masks",
                "annotations or labels",
                "candidate or comparator model outputs",
                "development pilot results",
                "confirmatory holdout outcomes",
            ],
            "statement": (
                "The ranking depends only on (salt, seed, category, sequence_id). It cannot be "
                "influenced by any model outcome."
            ),
        },
        "provenance": {
            "pool_manifest_root_sha256": pool_manifest.get("root_sha256"),
            "pool_manifest_inputs": pool_manifest.get("inputs"),
            "rule_id": pool_manifest.get("rule_id"),
        },
        "reproducibility": {
            "command": "python scripts/build_g5_h0_freeze_candidate.py",
            "expected_seed": seed,
            "expected_salt": salt,
            "expected_ranking_sha256": ranking_sha256,
        },
        "blocking_conditions": [
            "owner signature to freeze H-0",
            "named custodian before H-1 reservation",
            "n frozen at H-7 (ranking is already committed)",
        ],
    }
    return {**body, "root_sha256": sha256_bytes(canonical_json_bytes(body))}


def verify_h0_freeze_candidate(payload: Mapping[str, Any]) -> str:
    """Recompute the root, re-derive the ranking, and refuse an unsigned freeze."""
    if payload.get("schema") != H0_FREEZE_SCHEMA:
        raise H0FreezeError("unexpected H-0 freeze schema")
    if payload.get("frozen") is not False:
        raise H0FreezeError(
            "a freeze candidate may not claim frozen=true; freezing requires an owner signature "
            "recorded through the owner decision process"
        )
    if payload.get("status") != H0_STATUS:
        raise H0FreezeError(f"unexpected H-0 status {payload.get('status')!r}")

    selection = payload.get("selection") or {}
    salt = selection.get("salt")
    seed = selection.get("seed")
    ranking = selection.get("per_category_full_ranking") or {}
    categories = (payload.get("decisions", {}).get("OD-D14-4", {}) or {}).get("categories") or []
    if set(ranking) != set(categories):
        raise H0FreezeError("committed ranking does not cover exactly the approved categories")
    for category, ids in ranking.items():
        expected = ranking_for_category(ids, category=category, seed=seed, salt=salt)
        if expected != list(ids):
            raise H0FreezeError(f"committed ranking for {category!r} is not the salted ranking")
        if len(ids) != len(set(ids)):
            raise H0FreezeError(f"committed ranking for {category!r} has duplicate IDs")

    reserve = set((payload.get("decisions", {}).get("OD-D14-3", {}) or {}).get("reserve_sequence_ids") or [])
    evaluated = {sid for ids in ranking.values() for sid in ids}
    if reserve & evaluated:
        raise H0FreezeError("many-view reserve sequences appear in the committed ranking")

    body = {k: v for k, v in payload.items() if k != "root_sha256"}
    expected_root = sha256_bytes(canonical_json_bytes(body))
    if payload.get("root_sha256") != expected_root:
        raise H0FreezeError("H-0 freeze candidate root does not match its content")
    return expected_root


__all__ = [
    "H0_FREEZE_ID",
    "H0_FREEZE_SCHEMA",
    "H0FreezeError",
    "PRIMARY_FRAME_FLOOR",
    "SELECTION_SALT",
    "SELECTION_SEED",
    "SENSITIVITY_FRAME_FLOOR",
    "build_h0_freeze_candidate",
    "ranking_for_category",
    "verify_h0_freeze_candidate",
]
