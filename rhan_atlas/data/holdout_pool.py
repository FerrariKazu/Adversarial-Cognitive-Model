"""H-0 holdout reservation rule: the candidate pool, computed from metadata only.

The rule this module encodes is the one `G5_CRITICAL_PATH_RECONCILIATION.md` §7
calls H-0:

* the universe is the authoritative few-view test partition
  (``set_lists_fewview_test.json``), not the inventory's ``split_proxy`` column,
  which also counts CO3D's single-sequence ``manyview_test_0`` files;
* category-stratified over the ten binding categories;
* ascending canonical sequence-ID order inside each category;
* the **whole surviving pool** is what gets sealed, not a hand-picked subset;
* the evaluation set is the first *n* of each category, where *n* is frozen later
  (H-7);
* no image, no label, and no model output is consulted.

This module computes a *candidate* pool. It is not a reservation and not a seal:

* `status` is always ``DRAFT_UNRESERVED_UNSEALED``;
* `reserved`, `sealed` and `labels_opened` are always false;
* every sequence carries ``confirmatory_eligible: False`` and
  ``near_duplicate_audit: "not_performed"``, because metadata capacity is not
  verified eligibility.

A real reservation needs R-04 granted and a named custodian (H-1); a real seal is
:func:`rhan_atlas.data.holdout.seal_holdout`, which refuses without a
``confirmatory_holdout`` authorization record.

Canonical-ID order is frozen as **numeric component order**: a sequence ID is
split on ``_`` and compared as a tuple of integers, so ``38_1709_5104`` precedes
``171_18628_34226``. IDs that are not purely numeric are ordered after those that
are, by byte order. This is a definition chosen for reproducibility, not
inherited from CO3D.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from rhan_atlas.serialization.canonical import canonical_json_bytes, sha256_bytes

SCHEMA = "rhan-atlas/g5-holdout-pool-draft/v1"
RULE_ID = "h0-category-stratified-canonical-id-v1"
DRAFT_STATUS = "DRAFT_UNRESERVED_UNSEALED"

#: The ten categories the G5-v2 estimand is defined over.
BINDING_CATEGORIES: tuple[str, ...] = (
    "apple",
    "banana",
    "bottle",
    "bowl",
    "cake",
    "cup",
    "donut",
    "orange",
    "sandwich",
    "vase",
)

#: Eligibility rules, weakest to strongest. The metadata columns come from
#: `research/stage1d_m1_approval_capacity_v1/co3d_exact_sequence_inventory.csv`.
#: ``three_frame`` is the owner-approved D-14 primary floor (OD-D14-1).
ELIGIBILITY_RULES: tuple[str, ...] = ("any", "three_frame", "six_frame", "eight_frame")

#: The inventory's `split_proxy` column counts a sequence as test when it appears in
#: any `*_test*` set list, which includes CO3D's single-sequence `manyview_test_0`
#: files. The authoritative few-view partition is the `test` key of
#: `set_lists_fewview_test.json`; H-0 uses that when it is supplied.
PROXY_SPLIT_SOURCE = "inventory_split_proxy"
AUTHORITATIVE_SPLIT_SOURCE = "upstream_set_lists_fewview_test"
SPLIT_SOURCES: tuple[str, ...] = (PROXY_SPLIT_SOURCE, AUTHORITATIVE_SPLIT_SOURCE)


class PoolIntegrityError(ValueError):
    """Raised when a candidate pool or a reservation selection is not well formed."""


def canonical_id_key(sequence_id: str) -> tuple[int, tuple[int, ...], str]:
    """Sort key for canonical sequence-ID order (documented in the module docstring)."""
    if not isinstance(sequence_id, str) or not sequence_id.strip():
        raise PoolIntegrityError("sequence_id must be a non-empty string")
    parts = sequence_id.split("_")
    if parts and all(part.isdigit() for part in parts):
        return (0, tuple(int(part) for part in parts), sequence_id)
    return (1, (), sequence_id)


@dataclass(frozen=True)
class InventoryRow:
    """The metadata a candidate pool is allowed to see. No paths, no pixels."""

    category: str
    sequence_id: str
    split: str
    at_least_6_frames: bool
    at_least_8_frames: bool
    valid_frames: int | None = None

    def __post_init__(self) -> None:
        if not self.category.strip():
            raise PoolIntegrityError("category must be non-empty")
        canonical_id_key(self.sequence_id)
        if self.split not in {"train", "dev", "test", "unknown"}:
            raise PoolIntegrityError(f"unexpected split value {self.split!r}")
        if self.at_least_8_frames and not self.at_least_6_frames:
            raise PoolIntegrityError(
                f"{self.sequence_id}: eight-frame eligibility implies six-frame eligibility"
            )
        if self.valid_frames is not None:
            if isinstance(self.valid_frames, bool) or not isinstance(self.valid_frames, int):
                raise PoolIntegrityError("valid_frames must be an integer")
            if self.valid_frames < 0:
                raise PoolIntegrityError("valid_frames must be non-negative")
            floor = 8 if self.at_least_8_frames else 6 if self.at_least_6_frames else 0
            if self.valid_frames < floor:
                raise PoolIntegrityError(
                    f"{self.sequence_id}: valid_frames={self.valid_frames} contradicts a "
                    f"{floor}-frame eligibility assertion"
                )


def _eligible(
    row: InventoryRow,
    rule: str,
    frames: int | None = None,
    frame_floor: int | None = None,
) -> bool:
    if frame_floor is not None:
        return row.valid_frames is not None and row.valid_frames >= frame_floor
    if frames is not None:
        floor = {"any": 0, "three_frame": 3, "six_frame": 6, "eight_frame": 8}[rule]
        return row.valid_frames is not None and row.valid_frames >= floor
    if rule == "three_frame":
        return row.at_least_6_frames or (
            row.valid_frames is not None and row.valid_frames >= 3
        )
    if rule == "any":
        return True
    if rule == "six_frame":
        return row.at_least_6_frames
    if rule == "eight_frame":
        return row.at_least_8_frames
    raise PoolIntegrityError(f"unknown eligibility rule {rule!r}; expected one of {ELIGIBILITY_RULES}")


def build_candidate_pool(
    rows: Iterable[InventoryRow],
    *,
    exposed_sequence_ids: Iterable[str],
    quarantined_sequence_ids: Iterable[str],
    eligibility: str = "eight_frame",
    frame_floor: int | None = None,
    categories: Sequence[str] = BINDING_CATEGORIES,
    test_sequence_ids: Mapping[str, Iterable[str]] | None = None,
    split_source: str = PROXY_SPLIT_SOURCE,
) -> dict[str, Any]:
    """Build the nominal candidate pool for one eligibility rule.

    Order of exclusion, each counted separately so nothing is silently dropped:
    wrong split, historically exposed, quarantined, then metadata-ineligible.

    ``test_sequence_ids`` replaces the inventory's ``split_proxy`` with an
    authoritative per-category test partition. It is refused if an ID is absent
    from the inventory or listed under a different category, because either
    would change the universe silently.
    """
    if split_source not in SPLIT_SOURCES:
        raise PoolIntegrityError(f"unknown split source {split_source!r}")
    if test_sequence_ids is None and split_source != PROXY_SPLIT_SOURCE:
        raise PoolIntegrityError("an authoritative split source needs test_sequence_ids")
    if test_sequence_ids is not None and split_source != AUTHORITATIVE_SPLIT_SOURCE:
        raise PoolIntegrityError("test_sequence_ids must be labelled with the authoritative split source")
    if eligibility not in ELIGIBILITY_RULES:
        raise PoolIntegrityError(f"unknown eligibility rule {eligibility!r}")
    if frame_floor is not None:
        if isinstance(frame_floor, bool) or not isinstance(frame_floor, int) or frame_floor < 1:
            raise PoolIntegrityError("frame_floor must be a positive integer")
    category_set = tuple(categories)
    if not category_set or len(set(category_set)) != len(category_set):
        raise PoolIntegrityError("categories must be a non-empty sequence of unique names")

    exposed = {sid for sid in exposed_sequence_ids}
    quarantined = {sid for sid in quarantined_sequence_ids}

    authoritative: dict[str, set[str]] | None = None
    if test_sequence_ids is not None:
        authoritative = {}
        for category, ids in test_sequence_ids.items():
            if category in authoritative:
                raise PoolIntegrityError(f"category {category!r} listed twice")
            authoritative[category] = {str(sid) for sid in ids}

    kept: dict[str, list[str]] = {category: [] for category in category_set}
    seen: dict[str, str] = {}
    excluded = {
        "not_test_split": 0,
        "not_authoritative_test": 0,
        "exposed": 0,
        "quarantined": 0,
        "ineligible": 0,
        "unknown_category": 0,
    }

    for row in rows:
        if row.sequence_id in seen:
            raise PoolIntegrityError(f"duplicate sequence {row.sequence_id} in candidate inventory")
        seen[row.sequence_id] = row.category
        if row.category not in kept:
            excluded["unknown_category"] += 1
            continue
        if authoritative is None:
            if row.split != "test":
                excluded["not_test_split"] += 1
                continue
        elif row.sequence_id not in authoritative.get(row.category, set()):
            excluded["not_authoritative_test"] += 1
            continue
        if row.sequence_id in exposed:
            excluded["exposed"] += 1
            continue
        if row.sequence_id in quarantined:
            excluded["quarantined"] += 1
            continue
        if not _eligible(row, eligibility, row.valid_frames, frame_floor):
            excluded["ineligible"] += 1
            continue
        kept[row.category].append(row.sequence_id)

    if authoritative is not None:
        for category, ids in authoritative.items():
            for sequence_id in ids:
                actual = seen.get(sequence_id)
                if actual is None:
                    raise PoolIntegrityError(
                        f"authoritative test sequence {sequence_id} is absent from the inventory"
                    )
                if actual != category:
                    raise PoolIntegrityError(
                        f"authoritative test sequence {sequence_id} is inventoried under "
                        f"{actual!r}, not {category!r}"
                    )

    per_category = {
        category: sorted(ids, key=canonical_id_key) for category, ids in kept.items()
    }
    sequences = [sid for category in category_set for sid in per_category[category]]
    if len(sequences) != len(set(sequences)):
        raise PoolIntegrityError("a sequence appears in more than one category")

    return {
        "schema": SCHEMA,
        "rule_id": RULE_ID,
        "status": DRAFT_STATUS,
        "categories": list(category_set),
        "eligibility_rule": (
            eligibility if frame_floor is None else f"frame_floor>={frame_floor}"
        ),
        "frame_floor": frame_floor,
        "split_source": split_source,
        "order": "ascending numeric-component sequence-ID order within each category",
        "counts": {
            "sequences": len(sequences),
            "authoritative_test_sequences": (
                None
                if authoritative is None
                else sum(
                    len(ids)
                    for category, ids in authoritative.items()
                    if category in kept
                )
            ),
            "per_category": {category: len(ids) for category, ids in per_category.items()},
            "excluded": excluded,
        },
        "per_category": per_category,
        "sequences": sequences,
        "reserved": False,
        "sealed": False,
        "labels_opened": False,
        "near_duplicate_audit": "not_performed",
        "confirmatory_eligible": False,
    }


def select_evaluation_subset(
    pool: Mapping[str, Any], *, n_per_category: int
) -> dict[str, Any]:
    """The first *n* of each category — the only selection the H-0 rule allows.

    Refuses rather than truncating: if any category cannot supply *n* sequences the
    pool cannot support that design, and a short category may not be filled from
    another one.
    """
    if not isinstance(n_per_category, int) or isinstance(n_per_category, bool) or n_per_category < 1:
        raise PoolIntegrityError("n_per_category must be a positive integer")
    per_category = pool.get("per_category") or {}
    categories = list(pool.get("categories") or [])
    if not categories or set(per_category) != set(categories):
        raise PoolIntegrityError("pool categories and per-category lists disagree")
    short = {c: len(per_category[c]) for c in categories if len(per_category[c]) < n_per_category}
    if short:
        raise PoolIntegrityError(
            f"n_per_category={n_per_category} exceeds the pool in {short}; the design is not supported"
        )
    selection = {c: list(per_category[c][:n_per_category]) for c in categories}
    body = {"n_per_category": n_per_category, "per_category": selection}
    return {
        **body,
        "sequences": [sid for c in categories for sid in selection[c]],
        "selection_sha256": sha256_bytes(canonical_json_bytes(body)),
    }


def frame_threshold_table(
    rows: Iterable[InventoryRow],
    *,
    test_sequence_ids: Mapping[str, Iterable[str]],
    exposed_sequence_ids: Iterable[str],
    quarantined_sequence_ids: Iterable[str] = (),
    thresholds: Sequence[int] = (3, 4, 5, 6, 8, 10, 12),
    categories: Sequence[str] = BINDING_CATEGORIES,
) -> dict[str, Any]:
    """Per-category candidate counts at several minimum distinct-frame floors.

    The table is descriptive: it reports what the metadata supports at each floor
    so a frame floor can be argued on its merits, not chosen to make a category
    reach a target. Counts are before any near-duplicate exclusion, and nominal
    capacity is not verified eligibility.
    """
    floors = tuple(thresholds)
    if not floors or any(
        isinstance(t, bool) or not isinstance(t, int) or t < 1 for t in floors
    ):
        raise PoolIntegrityError("thresholds must be positive integers")
    if list(floors) != sorted(set(floors)):
        raise PoolIntegrityError("thresholds must be unique and ascending")

    category_set = tuple(categories)
    if not category_set or len(set(category_set)) != len(category_set):
        raise PoolIntegrityError("categories must be a non-empty sequence of unique names")

    authoritative = {category: {str(sid) for sid in ids} for category, ids in test_sequence_ids.items()}
    exposed = {sid for sid in exposed_sequence_ids}
    quarantined = {sid for sid in quarantined_sequence_ids}

    frames: dict[str, list[int]] = {category: [] for category in category_set}
    seen: dict[str, str] = {}
    for row in rows:
        if row.sequence_id in seen:
            raise PoolIntegrityError(f"duplicate sequence {row.sequence_id} in candidate inventory")
        seen[row.sequence_id] = row.category
        if row.category not in frames or row.sequence_id not in authoritative.get(row.category, set()):
            continue
        if row.sequence_id in exposed or row.sequence_id in quarantined:
            continue
        if row.valid_frames is None:
            raise PoolIntegrityError(
                f"{row.sequence_id}: a frame-threshold table needs valid_frames on every candidate row"
            )
        frames[row.category].append(row.valid_frames)

    for category, ids in authoritative.items():
        for sequence_id in ids:
            actual = seen.get(sequence_id)
            if actual is None:
                raise PoolIntegrityError(
                    f"authoritative test sequence {sequence_id} is absent from the inventory"
                )
            if actual != category:
                raise PoolIntegrityError(
                    f"authoritative test sequence {sequence_id} is inventoried under "
                    f"{actual!r}, not {category!r}"
                )

    per_threshold: dict[str, Any] = {}
    for floor in floors:
        per_category = {
            category: sum(1 for value in values if value >= floor)
            for category, values in frames.items()
        }
        per_threshold[str(floor)] = {
            "total": sum(per_category.values()),
            "per_category": per_category,
            "categories_at_or_above_ten": sorted(
                category for category, count in per_category.items() if count >= 10
            ),
        }

    all_frames = [value for values in frames.values() for value in values]
    stats = {
        "per_category": {category: len(values) for category, values in frames.items()},
        "frames": {category: sum(values) for category, values in frames.items()},
        "total_sequences": len(all_frames),
        "total_frames": sum(all_frames),
        "min_frames": min(all_frames) if all_frames else 0,
        "max_frames": max(all_frames) if all_frames else 0,
        "median_frames": statistics.median_low(all_frames) if all_frames else 0,
    }
    return {
        "split_source": AUTHORITATIVE_SPLIT_SOURCE,
        "thresholds": list(floors),
        "per_threshold": per_threshold,
        "candidate_frame_counts": stats,
        "note": (
            "Nominal metadata capacity at each minimum distinct-frame floor, before any "
            "near-duplicate exclusion. Not verified eligibility, not a reservation."
        ),
    }


def build_pool_manifest(
    pools: Mapping[str, Mapping[str, Any]],
    *,
    inputs: Mapping[str, Any],
    generated_at_utc: str,
) -> dict[str, Any]:
    """Assemble the content-addressed draft artifact over one pool per rule."""
    if not pools:
        raise PoolIntegrityError("a pool manifest needs at least one eligibility rule")
    body = {
        "schema": SCHEMA,
        "rule_id": RULE_ID,
        "status": DRAFT_STATUS,
        "inputs": dict(inputs),
        "pools": {rule: dict(pool) for rule, pool in sorted(pools.items())},
        "reservation": {
            "reserved": False,
            "sealed": False,
            "custodian": None,
            "authorization_record": None,
            "n_per_category": None,
            "n_status": "UNRESOLVED (H-7)",
            "near_duplicate_audit": "not_performed",
        },
        "binding_statement": (
            "Nominal metadata capacity, not verified eligibility. No sequence is reserved, "
            "sealed, audited, or confirmatory-eligible."
        ),
    }
    return {**body, "generated_at_utc": generated_at_utc, "root_sha256": _root(body)}


def _root(body: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_json_bytes(body))


def verify_pool_manifest(payload: Mapping[str, Any]) -> str:
    """Recompute the content root and refuse any claim of reservation or sealing."""
    if payload.get("schema") != SCHEMA:
        raise PoolIntegrityError("unexpected pool-manifest schema")
    if payload.get("status") != DRAFT_STATUS:
        raise PoolIntegrityError(f"unexpected pool status {payload.get('status')!r}")
    reservation = payload.get("reservation") or {}
    for flag in ("reserved", "sealed"):
        if reservation.get(flag) is not False:
            raise PoolIntegrityError(
                f"a draft pool manifest may not claim {flag}=true; use seal_holdout"
            )
    if reservation.get("authorization_record") is not None:
        raise PoolIntegrityError("a draft pool manifest may not cite an authorization record")
    for rule, pool in (payload.get("pools") or {}).items():
        if pool.get("reserved") or pool.get("sealed") or pool.get("labels_opened"):
            raise PoolIntegrityError(f"pool {rule!r} claims a reservation, seal or labels")
        if pool.get("confirmatory_eligible"):
            raise PoolIntegrityError(f"pool {rule!r} claims confirmatory eligibility")
    body = {k: v for k, v in payload.items() if k not in {"root_sha256", "generated_at_utc"}}
    expected = _root(body)
    if payload.get("root_sha256") != expected:
        raise PoolIntegrityError("pool-manifest root does not match its content")
    return expected


def select_evaluation_subset_random(
    pool: Mapping[str, Any],
    *,
    n_per_category: int | Mapping[str, int],
    seed: int,
    salt: str = "h0-category-stratified-random-rank-v1",
) -> dict[str, Any]:
    """Proposed (DRAFT) selection rule: deterministic category-stratified random ranking.

    This is **not** the frozen H-0 rule. It is a proposed replacement for the
    canonical-ID-first-n rule, offered because ascending canonical-ID order may
    carry systematic selection bias (CO3D IDs encode capture order). It is
    documented here so its algorithm and seed protocol can be reviewed and tested
    before any freeze.

    Algorithm (order-independent and reproducible):

    1. For every category, for every sequence ID in that category's surviving
       pool, compute ``score = SHA-256(salt || "|" || seed || "|" || category
       || "|" || sequence_id)`` as a hex string.
    2. Sort the sequences of that category by ``(score, sequence_id)`` ascending.
       The ``sequence_id`` tie-breaker is defensive only; SHA-256 collisions are
       not expected.
    3. Take the first ``n`` of that category, where ``n`` is the per-category
       count (a single int broadcast to all categories, or a dict giving one count
       per category).
    4. Concatenate categories in the pool's declared category order.

    Seed protocol (must be frozen before any model or pilot outcome can influence
    selection): ``seed`` is a non-negative integer recorded in the preregistration
    artifact. It is chosen once, before candidate/comparator training, and is not
    derived from performance. ``salt`` identifies the algorithm version; changing
    the salt changes every selection and is a protocol deviation.

    The entire surviving pool remains sealed; this function only chooses which
    sealed sequences are *evaluated*. No sequence is chosen on model performance.

    Refuses rather than truncating: if any category cannot supply its ``n``.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise PoolIntegrityError("seed must be a non-negative integer")
    if not isinstance(salt, str) or not salt.strip():
        raise PoolIntegrityError("salt must be a non-empty string")

    per_category = pool.get("per_category") or {}
    categories = list(pool.get("categories") or [])
    if not categories or set(per_category) != set(categories):
        raise PoolIntegrityError("pool categories and per-category lists disagree")

    # Normalise n_per_category to a per-category dict.
    if isinstance(n_per_category, Mapping):
        n_map = {c: n_per_category[c] for c in categories}
        for c in categories:
            if c not in n_per_category:
                raise PoolIntegrityError(f"missing n for category {c!r}")
    elif isinstance(n_per_category, bool) or not isinstance(n_per_category, int):
        raise PoolIntegrityError("n_per_category must be a positive int or a mapping")
    else:
        n_map = {c: n_per_category for c in categories}

    for c in categories:
        n = n_map[c]
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise PoolIntegrityError(f"n_per_category[{c!r}] must be a positive integer")
        if n > len(per_category[c]):
            raise PoolIntegrityError(
                f"n_per_category={n} exceeds the pool in {c!r} "
                f"({len(per_category[c])} available)"
            )

    import hashlib

    selection: dict[str, list[str]] = {}
    for category in categories:
        ranked = sorted(
            per_category[category],
            key=lambda sid: (
                hashlib.sha256(
                    f"{salt}|{seed}|{category}|{sid}".encode("ascii")
                ).hexdigest(),
                sid,
            ),
        )
        selection[category] = list(ranked[: n_map[category]])

    body = {
        "rule": "random_ranked",
        "salt": salt,
        "seed": seed,
        "n_per_category": n_map,
        "per_category": selection,
    }
    return {
        **body,
        "sequences": [sid for c in categories for sid in selection[c]],
        "selection_sha256": sha256_bytes(canonical_json_bytes(body)),
    }
