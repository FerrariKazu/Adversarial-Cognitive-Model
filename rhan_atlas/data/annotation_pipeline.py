"""Annotation acquisition, box derivation, and content-addressed manifests.

Stage 5 of the G5 closure programme needs mask-derived bounding boxes with
recorded provenance. Acquisition itself is blocked on institutional authorization,
so this module does two things:

1. It provides the deterministic, testable parts that do not need data:
   mask-to-box derivation, annotation-to-frame matching, manifest construction
   and verification, sequence-disjoint split auditing, duplicate auditing, and
   exclusion preservation.
2. It refuses to start any acquisition unless an explicit
   ``annotation_acquisition`` authorization record exists. There is no bypass
   flag, and a manifest or a licence cannot satisfy the check.

Everything here is prepared, not executed. ``BOX_DERIVATION_RULE`` is a
*candidate* rule and is marked ``frozen=False``: the Stage 5 instruction to use a
frozen threshold cannot be satisfied by this repository today, because no
acquisition authorization exists and no owner decision has fixed the rule.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from rhan_atlas.governance.authorization import AuthorizationRegistry
from rhan_atlas.serialization.canonical import canonical_json_bytes, sha256_bytes

PROVENANCE_NATIVE = "native"
PROVENANCE_DERIVED = "derived"
VALID_PROVENANCE = (PROVENANCE_NATIVE, PROVENANCE_DERIVED)

MANIFEST_SCHEMA = "rhan-annotation-manifest/v1"
HEX64 = set("0123456789abcdef")


class SupervisionUnavailable(RuntimeError):
    """Raised when an operation needs supervision that is not present locally."""


class AuthorizationBlocked(RuntimeError):
    """Raised when an operation needs an authorization record that does not exist."""

    def __init__(self, category: str, blockers: Sequence[dict[str, str]]):
        self.category = category
        self.blockers = list(blockers)
        super().__init__(
            f"authorization category {category!r} is not granted: "
            + ", ".join(f"{b['category']}={b['status']}" for b in self.blockers)
        )


class ManifestIntegrityError(ValueError):
    """Raised when a manifest or annotation record fails verification."""


@dataclass(frozen=True)
class BoxDerivationRule:
    """Candidate mask -> box rule. Not frozen until the owner records one."""

    name: str = "mask-bbox-v1"
    mask_threshold: float = 0.5
    min_area_px: int = 1
    coordinate_convention: str = "xyxy-halfopen"
    frozen: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.mask_threshold < 1.0:
            raise ValueError("mask_threshold must be in [0, 1)")
        if self.min_area_px < 1:
            raise ValueError("min_area_px must be >= 1")
        if self.coordinate_convention != "xyxy-halfopen":
            raise ValueError("only xyxy-halfopen is supported")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mask_threshold": self.mask_threshold,
            "min_area_px": self.min_area_px,
            "coordinate_convention": self.coordinate_convention,
            "frozen": self.frozen,
        }

    def require_frozen(self) -> None:
        if not self.frozen:
            raise SupervisionUnavailable(
                f"box derivation rule {self.name!r} is a candidate, not a frozen rule"
            )


# Frozen 2026-11-29 after validation over all 702 acquired development masks
# (G5_MASK_PIPELINE_VALIDATION.json: 0 mismatches, max |delta| = 0).
BOX_DERIVATION_RULE = BoxDerivationRule(frozen=True)


def derive_box(mask: Any, rule: BoxDerivationRule = BOX_DERIVATION_RULE) -> dict[str, Any]:
    """Derive one tight axis-aligned box from a 2-D mask.

    Returns ``{"box": [x0, y0, x1, y1], "area_px": n, "provenance": "derived",
    "rule": rule.to_dict()}`` or ``None`` when the mask has no pixel above the
    threshold or the resulting area is below ``min_area_px``. A derived box is
    never labelled native.
    """
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {array.shape}")
    if array.size == 0:
        raise ValueError("mask is empty")
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"mask must be numeric, got dtype {array.dtype}")
    if np.isnan(array).any():
        raise ValueError("mask contains NaN")
    if array.min() < 0.0 or array.max() > 1.0:
        raise ValueError("mask values must lie in [0, 1]")

    above = array > rule.mask_threshold
    if not above.any():
        return None
    rows = np.where(above.any(axis=1))[0]
    cols = np.where(above.any(axis=0))[0]
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    area = int(above.sum())
    if area < rule.min_area_px:
        return None
    return {
        "box": [x0, y0, x1, y1],
        "area_px": area,
        "mask_shape": [int(array.shape[0]), int(array.shape[1])],
        "provenance": PROVENANCE_DERIVED,
        "rule": rule.to_dict(),
        "rule_sha256": sha256_bytes(canonical_json_bytes(rule.to_dict())),
    }


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and set(value.lower()) <= HEX64


@dataclass(frozen=True)
class AnnotationRecord:
    """One frame's supervision. ``box_provenance`` distinguishes native from derived."""

    sequence_id: str
    frame_id: str
    category: str
    partition: str
    box: tuple[float, float, float, float]
    box_provenance: str
    source: str
    annotation_sha256: str
    mask_sha256: str | None = None
    rule_sha256: str | None = None

    def __post_init__(self) -> None:
        for name, value in (("sequence_id", self.sequence_id), ("frame_id", self.frame_id)):
            if not isinstance(value, str) or not value.strip():
                raise ManifestIntegrityError(
                    f"{name} must be a non-empty string (S-11: frame identity is mandatory)"
                )
        if not self.category.strip():
            raise ManifestIntegrityError("category is required")
        if self.partition not in ("train", "validation", "test", "holdout", "excluded"):
            raise ManifestIntegrityError(f"unknown partition {self.partition!r}")
        if self.box_provenance not in VALID_PROVENANCE:
            raise ManifestIntegrityError(
                f"box_provenance must be one of {VALID_PROVENANCE}, got {self.box_provenance!r}"
            )
        x0, y0, x1, y1 = self.box
        if not (x1 > x0 and y1 > y0):
            raise ManifestIntegrityError(f"degenerate box {self.box!r}")
        if self.box_provenance == PROVENANCE_DERIVED and not self.rule_sha256:
            raise ManifestIntegrityError("a derived box must record the derivation rule hash")
        if not _is_sha256(self.annotation_sha256):
            raise ManifestIntegrityError("annotation_sha256 must be a 64-character hex digest")
        if self.mask_sha256 is not None and not _is_sha256(self.mask_sha256):
            raise ManifestIntegrityError("mask_sha256 must be a 64-character hex digest")
        if not self.source.strip():
            raise ManifestIntegrityError("source is required")

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence_id": self.sequence_id,
            "frame_id": self.frame_id,
            "category": self.category,
            "partition": self.partition,
            "box": list(self.box),
            "box_provenance": self.box_provenance,
            "source": self.source,
            "annotation_sha256": self.annotation_sha256,
            "mask_sha256": self.mask_sha256,
            "rule_sha256": self.rule_sha256,
        }


def verify_mask_hash(path: str | Path, expected_sha256: str) -> str:
    if not _is_sha256(expected_sha256):
        raise ManifestIntegrityError("expected_sha256 must be a 64-character hex digest")
    actual = sha256_file(path)
    if actual != expected_sha256.lower():
        raise ManifestIntegrityError(
            f"mask hash mismatch for {path}: expected {expected_sha256}, got {actual}"
        )
    return actual


def match_annotations_to_frames(
    annotations: Iterable[AnnotationRecord], frames: Iterable[tuple[str, str]]
) -> dict[str, Any]:
    """Match supervision to ``(sequence_id, frame_id)`` pairs.

    Requires a 1:1 match: every frame has exactly one annotation, and no
    annotation refers to a frame outside the frozen frame list. Missing
    supervision is an error, never an empty box, because an empty box would
    silently turn a missed object into a negative.
    """
    ann = list(annotations)
    frame_list = list(frames)
    if not frame_list:
        raise SupervisionUnavailable("no frames supplied; cannot match supervision")
    seen: dict[tuple[str, str], AnnotationRecord] = {}
    for record in ann:
        key = (record.sequence_id, record.frame_id)
        if key in seen:
            raise ManifestIntegrityError(f"duplicate annotation for frame {key}")
        seen[key] = record
    frame_keys = set(frame_list)
    if len(frame_keys) != len(frame_list):
        raise ManifestIntegrityError("duplicate frame keys in the frame list")
    missing = sorted(frame_keys - set(seen))
    orphan = sorted(set(seen) - frame_keys)
    if missing:
        raise SupervisionUnavailable(
            f"{len(missing)} frames have no annotation (first: {missing[0]})"
        )
    if orphan:
        raise ManifestIntegrityError(
            f"{len(orphan)} annotations refer to unknown frames (first: {orphan[0]})"
        )
    return {"matched": len(frame_list), "annotations": [seen[k] for k in sorted(seen)]}


def build_annotation_manifest(
    records: Iterable[AnnotationRecord],
    *,
    subject: str,
    partitions: Sequence[str] = ("train", "validation", "test"),
    excluded_sequences: Sequence[str] = (),
    createdAtUtc: str | None = None,
) -> dict[str, Any]:
    """Build a content-addressed annotation manifest.

    The root hash covers the sorted records, the subject, the partition list, the
    exclusion list, and the schema string, so any change to any of them changes
    the manifest identity.
    """
    recs = sorted(records, key=lambda r: (r.partition, r.sequence_id, r.frame_id))
    if not recs:
        raise ManifestIntegrityError("cannot build a manifest with no records")
    excluded = set(excluded_sequences)
    overlap = excluded & {r.sequence_id for r in recs}
    if overlap:
        raise ManifestIntegrityError(
            f"excluded sequences appear in the manifest: {sorted(overlap)}"
        )
    split = audit_sequence_disjoint_splits([r.to_dict() for r in recs])
    if not split["disjoint"]:
        raise ManifestIntegrityError(f"sequence-disjoint split violated: {split['overlaps']}")
    payload = {
        "schema": MANIFEST_SCHEMA,
        "subject": subject,
        "partitions": list(partitions),
        "excluded_sequences": sorted(excluded),
        "records": [r.to_dict() for r in recs],
    }
    root = sha256_bytes(canonical_json_bytes(payload))
    counts: dict[str, int] = {}
    for record in recs:
        counts[record.partition] = counts.get(record.partition, 0) + 1
    return {
        **payload,
        "created_at_utc": createdAtUtc,
        "record_count": len(recs),
        "partition_counts": counts,
        "sequence_count": len({r.sequence_id for r in recs}),
        "root_sha256": root,
    }


def verify_annotation_manifest(manifest: dict[str, Any]) -> str:
    """Recompute the root hash and check every record's shape. Returns the root."""
    required = {"schema", "subject", "partitions", "excluded_sequences", "records", "root_sha256"}
    missing = required - set(manifest)
    if missing:
        raise ManifestIntegrityError(f"manifest missing fields: {sorted(missing)}")
    if manifest["schema"] != MANIFEST_SCHEMA:
        raise ManifestIntegrityError(f"unexpected manifest schema {manifest['schema']!r}")
    records = manifest["records"]
    if not records:
        raise ManifestIntegrityError("manifest has no records")
    for entry in records:
        AnnotationRecord(
            sequence_id=entry["sequence_id"],
            frame_id=entry["frame_id"],
            category=entry["category"],
            partition=entry["partition"],
            box=tuple(entry["box"]),
            box_provenance=entry["box_provenance"],
            source=entry["source"],
            annotation_sha256=entry["annotation_sha256"],
            mask_sha256=entry.get("mask_sha256"),
            rule_sha256=entry.get("rule_sha256"),
        )
    payload = {k: manifest[k] for k in ("schema", "subject", "partitions", "excluded_sequences", "records")}
    root = sha256_bytes(canonical_json_bytes(payload))
    if root != manifest["root_sha256"]:
        raise ManifestIntegrityError(
            f"manifest root mismatch: recorded {manifest['root_sha256']}, recomputed {root}"
        )
    return root


def audit_sequence_disjoint_splits(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Detect any source sequence appearing in more than one partition."""
    by_partition: dict[str, set[str]] = {}
    for row in rows:
        by_partition.setdefault(row["partition"], set()).add(row["sequence_id"])
    overlaps: list[dict[str, Any]] = []
    parts = sorted(by_partition)
    for i, left in enumerate(parts):
        for right in parts[i + 1 :]:
            shared = sorted(by_partition[left] & by_partition[right])
            if shared:
                overlaps.append(
                    {"partitions": [left, right], "sequences": shared, "count": len(shared)}
                )
    return {
        "disjoint": not overlaps,
        "overlaps": overlaps,
        "counts": {p: len(v) for p, v in sorted(by_partition.items())},
    }


def audit_duplicate_content(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Detect duplicate frame identities and duplicate content hashes.

    Duplicate content across partitions is treated as potential leakage and is
    reported separately from duplicates inside one partition.
    """
    by_key: dict[tuple[str, str], int] = {}
    by_hash: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        key = (row["sequence_id"], row["frame_id"])
        by_key[key] = by_key.get(key, 0) + 1
        digest = row.get("annotation_sha256") or row.get("sha256")
        if digest:
            by_hash.setdefault(digest, []).append(row)
    duplicate_frames = sorted(k for k, n in by_key.items() if n > 1)
    cross_partition: list[dict[str, Any]] = []
    within_partition: list[dict[str, Any]] = []
    for digest, group in by_hash.items():
        if len(group) < 2:
            continue
        parts = {r["partition"] for r in group}
        entry = {
            "sha256": digest,
            "count": len(group),
            "partitions": sorted(parts),
            "frames": sorted(f"{r['sequence_id']}/{r['frame_id']}" for r in group),
        }
        (cross_partition if len(parts) > 1 else within_partition).append(entry)
    return {
        "clean": not duplicate_frames and not cross_partition,
        "duplicate_frame_keys": [f"{s}/{f}" for s, f in duplicate_frames],
        "cross_partition_duplicates": cross_partition,
        "within_partition_duplicates": within_partition,
    }


def require_acquisition_authorization(
    registry: AuthorizationRegistry, *, subject: str
) -> None:
    """Raise unless ``annotation_acquisition`` is granted for this subject.

    A grant for a different subject (e.g. CO3D development but not banana) does
    not carry over. The check runs before any network access, by design.
    """
    granted = [
        r
        for r in registry.for_category("annotation_acquisition")
        if r.subject == subject and r.covers("annotation_acquisition")
    ]
    if not granted:
        blockers = registry.blockers(["annotation_acquisition"])
        if not blockers:
            blockers = [{"category": "annotation_acquisition", "status": "subject_not_covered"}]
        raise AuthorizationBlocked("annotation_acquisition", blockers)


def write_manifest(manifest: dict[str, Any], path: str | Path) -> str:
    """Write the manifest and return the SHA-256 of the file bytes."""
    data = (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_bytes(data)
    if target.exists():
        target.unlink()
    tmp.rename(target)
    return hashlib.sha256(data).hexdigest()
