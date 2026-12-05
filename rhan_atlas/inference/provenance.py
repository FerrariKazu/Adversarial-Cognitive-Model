"""Verifiable 64-query inference provenance for G5-v2 candidates (F-10).

What this module proves
-----------------------
Given a frame manifest, a declared inference specification, a content-addressed
raw-query artifact and a candidate population, the verifier proves that:

* every evaluated frame has exactly 64 original query slots (0..63), each used
  once and never duplicated, omitted, fabricated or moved between frames;
* every candidate names its authoritative ``(sequence_id, frame_id)`` and its
  original query slot;
* the raw artifact's bytes hash to the declared SHA-256 under the project's
  canonical NPZ encoder, and its arrays have the documented dtype and shape;
* candidates are exactly what the declared decoder version derives from the
  corresponding raw query row;
* the frozen checkpoint, inference implementation/config and decoder version
  declared by the candidate agree with the frame record and the run
  specification.

What it does not prove
----------------------
This is **content-addressed provenance plus reproducible derivation**, not
cryptographic execution attestation.  It does not prove that the raw arrays
were produced by executing the checkpoint on the source frame, that the
inference host was uncompromised, or that the declared hashes describe the code
that actually ran.  Those are real-model emission obligations (status B in the
G5 audit); they require an actual frozen checkpoint and an instrumented
inference run.  Synthetic fixtures exercise status A only.

Canonical raw-output format
---------------------------
A raw artifact is a deterministic NPZ written by
``rhan_atlas.serialization.checkpoint.atomic_write_npz`` (fixed zip timestamp,
sorted member names, stored).  It contains exactly four arrays, all C-contiguous
and little-endian:

=============== ========== ============= =================================
name            dtype      shape         meaning
=============== ========== ============= =================================
objectness_logits ``<f4``   (64,)         raw objectness logit per query
boxes           ``<f4``    (64, 4)       raw normalized x1,y1,x2,y2
category_logits ``<f4``    (64, C)       raw category logits per query
query_slots     ``<i2``    (64,)         literal 0..63 in row order
=============== ========== ============= =================================

Row ``i`` is original query slot ``i``.  The artifact SHA-256 is the SHA-256 of
those exact NPZ bytes (``arrays_sha256``).  Decoder ``rhan-query-decoder/v1``
maps a row to ``score = sigmoid(objectness_logits[i])``, the raw box, and
``category = category_names[argmax(category_logits[i])]``.  There is no
thresholding and no reordering.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rhan_atlas.evaluation.detection import Box, DetectionCandidate
from rhan_atlas.evaluation.g5_contract import FrameManifest
from rhan_atlas.serialization.canonical import (
    atomic_write_json,
    canonical_json_bytes,
    read_json,
    sha256_bytes,
    sha256_canonical,
)
from rhan_atlas.serialization.checkpoint import (
    arrays_sha256,
    atomic_write_npz,
    read_npz,
)

QUERY_SLOTS = 64
RAW_OUTPUT_SCHEMA = "rhan-query-raw-output/v1"
PROVENANCE_SCHEMA = "rhan-query-provenance/v1"
DECODER_VERSION = "rhan-query-decoder/v1"
RAW_OUTPUT_ARRAYS = (
    "objectness_logits",
    "boxes",
    "category_logits",
    "query_slots",
)


class ProvenanceError(ValueError):
    """Raised when 64-query candidate provenance fails closed."""


def _require_sha256(value: Any, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ProvenanceError(f"{field} must be a 64-character hex SHA-256, got {value!r}")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ProvenanceError(f"{field} must be hexadecimal, got {value!r}") from exc
    if value.lower() != value:
        raise ProvenanceError(f"{field} must be lowercase hexadecimal, got {value!r}")
    return value


def _require_nonempty(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProvenanceError(f"{field} must be a non-empty string, got {value!r}")
    return value


@dataclass(frozen=True)
class InferenceSpec:
    """Declared inference implementation, checkpoint, config and decoder."""

    implementation_id: str
    implementation_sha256: str
    checkpoint_sha256: str
    config: Mapping[str, Any]
    category_names: tuple[str, ...]
    decoder_version: str = DECODER_VERSION

    def __post_init__(self) -> None:
        _require_nonempty(self.implementation_id, "implementation_id")
        _require_sha256(self.implementation_sha256, "implementation_sha256")
        _require_sha256(self.checkpoint_sha256, "checkpoint_sha256")
        _require_nonempty(self.decoder_version, "decoder_version")
        if not isinstance(self.config, Mapping):
            raise ProvenanceError("config must be a mapping")
        if not self.category_names:
            raise ProvenanceError("category_names must not be empty")
        names = tuple(self.category_names)
        for name in names:
            _require_nonempty(name, "category_names entry")
        if len(set(names)) != len(names):
            raise ProvenanceError("category_names must be unique")
        object.__setattr__(self, "category_names", names)
        object.__setattr__(self, "config", dict(self.config))
        # Reject non-canonical JSON before it can be hashed.
        canonical_json_bytes(dict(self.config))

    def config_sha256(self) -> str:
        return sha256_canonical(dict(self.config))

    def identity_sha256(self) -> str:
        return sha256_canonical(
            {
                "schema": "rhan-inference-spec/v1",
                "implementation_id": self.implementation_id,
                "implementation_sha256": self.implementation_sha256,
                "checkpoint_sha256": self.checkpoint_sha256,
                "config_sha256": self.config_sha256(),
                "category_names": list(self.category_names),
                "decoder_version": self.decoder_version,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "rhan-inference-spec/v1",
            "implementation_id": self.implementation_id,
            "implementation_sha256": self.implementation_sha256,
            "checkpoint_sha256": self.checkpoint_sha256,
            "config": dict(self.config),
            "config_sha256": self.config_sha256(),
            "category_names": list(self.category_names),
            "decoder_version": self.decoder_version,
            "identity_sha256": self.identity_sha256(),
        }


@dataclass(frozen=True)
class RawFrameOutput:
    """Complete 64-query raw detection-head output for one frame."""

    objectness_logits: np.ndarray
    boxes: np.ndarray
    category_logits: np.ndarray
    query_slots: np.ndarray

    def __post_init__(self) -> None:
        objectness = np.ascontiguousarray(
            np.asarray(self.objectness_logits, dtype="<f4")
        ).reshape(-1)
        boxes = np.ascontiguousarray(np.asarray(self.boxes, dtype="<f4"))
        categories = np.ascontiguousarray(
            np.asarray(self.category_logits, dtype="<f4")
        )
        slots = np.ascontiguousarray(np.asarray(self.query_slots, dtype="<i2")).reshape(-1)
        if objectness.shape != (QUERY_SLOTS,):
            raise ProvenanceError(
                f"objectness_logits must have shape ({QUERY_SLOTS},), got {objectness.shape}"
            )
        if boxes.shape != (QUERY_SLOTS, 4):
            raise ProvenanceError(
                f"boxes must have shape ({QUERY_SLOTS}, 4), got {boxes.shape}"
            )
        if categories.ndim != 2 or categories.shape[0] != QUERY_SLOTS or categories.shape[1] < 1:
            raise ProvenanceError(
                f"category_logits must have shape ({QUERY_SLOTS}, C), got {categories.shape}"
            )
        if slots.shape != (QUERY_SLOTS,):
            raise ProvenanceError(
                f"query_slots must have shape ({QUERY_SLOTS},), got {slots.shape}"
            )
        if not np.array_equal(slots, np.arange(QUERY_SLOTS, dtype="<i2")):
            raise ProvenanceError("query_slots must be exactly 0..63 in row order")
        for name, array in (
            ("objectness_logits", objectness),
            ("boxes", boxes),
            ("category_logits", categories),
        ):
            if not np.all(np.isfinite(array)):
                raise ProvenanceError(f"{name} contains non-finite values")
        if not np.all((boxes >= 0.0) & (boxes <= 1.0)):
            raise ProvenanceError("boxes must be normalized to [0,1]")
        if not np.all(boxes[:, 2] >= boxes[:, 0]) or not np.all(boxes[:, 3] >= boxes[:, 1]):
            raise ProvenanceError("boxes must be laid out as x1,y1,x2,y2")
        object.__setattr__(self, "objectness_logits", objectness)
        object.__setattr__(self, "boxes", boxes)
        object.__setattr__(self, "category_logits", categories)
        object.__setattr__(self, "query_slots", slots)

    @property
    def category_count(self) -> int:
        return int(self.category_logits.shape[1])

    def canonical_arrays(self) -> dict[str, np.ndarray]:
        return {
            "objectness_logits": self.objectness_logits,
            "boxes": self.boxes,
            "category_logits": self.category_logits,
            "query_slots": self.query_slots,
        }

    def sha256(self) -> str:
        return arrays_sha256(self.canonical_arrays())

    def write(self, directory: str | Path) -> str:
        digest = self.sha256()
        atomic_write_npz(Path(directory) / f"{digest}.npz", self.canonical_arrays())
        return digest

    @classmethod
    def from_npz(cls, path: str | Path) -> "RawFrameOutput":
        arrays = read_npz(path)
        if tuple(sorted(arrays)) != tuple(sorted(RAW_OUTPUT_ARRAYS)):
            raise ProvenanceError(
                "raw artifact must contain exactly "
                f"{sorted(RAW_OUTPUT_ARRAYS)}, got {sorted(arrays)}"
            )
        expected_dtypes = {
            "objectness_logits": np.dtype("<f4"),
            "boxes": np.dtype("<f4"),
            "category_logits": np.dtype("<f4"),
            "query_slots": np.dtype("<i2"),
        }
        for name, dtype in expected_dtypes.items():
            if arrays[name].dtype != dtype:
                raise ProvenanceError(
                    f"raw artifact {name} dtype must be {dtype}, got {arrays[name].dtype}"
                )
            if arrays[name].dtype.byteorder not in ("<", "=", "|"):
                raise ProvenanceError(f"raw artifact {name} must be little-endian")
        return cls(
            objectness_logits=arrays["objectness_logits"],
            boxes=arrays["boxes"],
            category_logits=arrays["category_logits"],
            query_slots=arrays["query_slots"],
        )


@dataclass(frozen=True)
class FrameInferenceRecord:
    """Provenance record binding one frame to its raw artifact and inference run."""

    sequence_id: str
    frame_id: str
    raw_output_sha256: str
    inference_sha256: str
    checkpoint_sha256: str
    decoder_version: str

    def __post_init__(self) -> None:
        _require_nonempty(self.sequence_id, "sequence_id")
        _require_nonempty(self.frame_id, "frame_id")
        _require_sha256(self.raw_output_sha256, "raw_output_sha256")
        _require_sha256(self.inference_sha256, "inference_sha256")
        _require_sha256(self.checkpoint_sha256, "checkpoint_sha256")
        _require_nonempty(self.decoder_version, "decoder_version")

    @property
    def key(self) -> tuple[str, str]:
        return (self.sequence_id, self.frame_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence_id": self.sequence_id,
            "frame_id": self.frame_id,
            "raw_output_sha256": self.raw_output_sha256,
            "inference_sha256": self.inference_sha256,
            "checkpoint_sha256": self.checkpoint_sha256,
            "decoder_version": self.decoder_version,
        }


@dataclass(frozen=True)
class QueryProvenanceManifest:
    """Content-addressed provenance manifest for an evaluated frame population."""

    frame_manifest_sha256: str
    records: tuple[FrameInferenceRecord, ...]

    def __post_init__(self) -> None:
        _require_sha256(self.frame_manifest_sha256, "frame_manifest_sha256")
        if not self.records:
            raise ProvenanceError("provenance manifest must contain at least one frame")
        keys = [record.key for record in self.records]
        if len(keys) != len(set(keys)):
            raise ProvenanceError("duplicate frame keys in provenance manifest")

    @property
    def records_by_key(self) -> dict[tuple[str, str], FrameInferenceRecord]:
        return {record.key: record for record in self.records}

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": PROVENANCE_SCHEMA,
            "frame_manifest_sha256": self.frame_manifest_sha256,
            "frame_count": len(self.records),
            "records": [
                record.to_dict()
                for record in sorted(self.records, key=lambda record: record.key)
            ],
        }

    def sha256(self) -> str:
        return sha256_bytes(canonical_json_bytes(self.to_dict()))

    def write(self, path: str | Path) -> str:
        atomic_write_json(path, self.to_dict())
        return self.sha256()

    @classmethod
    def read(cls, path: str | Path) -> "QueryProvenanceManifest":
        payload = read_json(path)
        if not isinstance(payload, dict) or payload.get("schema") != PROVENANCE_SCHEMA:
            raise ProvenanceError("provenance manifest schema mismatch")
        records = payload.get("records")
        if not isinstance(records, list):
            raise ProvenanceError("provenance manifest records must be a list")
        return cls(
            frame_manifest_sha256=payload.get("frame_manifest_sha256"),
            records=tuple(
                FrameInferenceRecord(
                    sequence_id=row["sequence_id"],
                    frame_id=row["frame_id"],
                    raw_output_sha256=row["raw_output_sha256"],
                    inference_sha256=row["inference_sha256"],
                    checkpoint_sha256=row["checkpoint_sha256"],
                    decoder_version=row["decoder_version"],
                )
                for row in records
            ),
        )


@dataclass(frozen=True)
class DecodedQuery:
    query_slot: int
    box: Box
    score: float
    category: str


def decode_query(raw: RawFrameOutput, query_slot: int, spec: InferenceSpec) -> DecodedQuery:
    """Decode one raw query row under ``rhan-query-decoder/v1``."""

    if not isinstance(query_slot, int) or isinstance(query_slot, bool):
        raise ProvenanceError(f"query_slot must be an integer, got {query_slot!r}")
    if not 0 <= query_slot < QUERY_SLOTS:
        raise ProvenanceError(f"query_slot must be in 0..63, got {query_slot}")
    if raw.category_count != len(spec.category_names):
        raise ProvenanceError(
            "raw category logits have "
            f"{raw.category_count} classes but the spec declares "
            f"{len(spec.category_names)}"
        )
    logit = float(raw.objectness_logits[query_slot])
    score = 1.0 / (1.0 + math.exp(-logit))
    box = Box.from_xyxy(*(float(value) for value in raw.boxes[query_slot]))
    category = spec.category_names[int(np.argmax(raw.category_logits[query_slot]))]
    return DecodedQuery(query_slot=query_slot, box=box, score=score, category=category)


def candidates_from_raw(
    sequence_id: str,
    frame_id: str,
    raw: RawFrameOutput,
    spec: InferenceSpec,
    *,
    candidate_prefix: str = "q",
) -> tuple[DetectionCandidate, ...]:
    """Derive all 64 candidate records from a raw output, with provenance."""

    raw_sha = raw.sha256()
    inference_sha = spec.identity_sha256()
    config_sha = spec.config_sha256()
    candidates: list[DetectionCandidate] = []
    for slot in range(QUERY_SLOTS):
        decoded = decode_query(raw, slot, spec)
        candidates.append(
            DetectionCandidate(
                box=decoded.box,
                score=decoded.score,
                category=decoded.category,
                sequence_id=sequence_id,
                frame_id=frame_id,
                candidate_id=f"{candidate_prefix}{slot:03d}",
                query_slot=slot,
                raw_output_sha256=raw_sha,
                inference_sha256=inference_sha,
                checkpoint_sha256=spec.checkpoint_sha256,
                config_sha256=config_sha,
                decoder_version=spec.decoder_version,
            )
        )
    return tuple(candidates)


def build_query_provenance(
    frame_manifest: FrameManifest,
    spec: InferenceSpec,
    raw_outputs: Mapping[tuple[str, str], RawFrameOutput],
    artifact_dir: str | Path,
) -> QueryProvenanceManifest:
    """Write raw artifacts and return the matching provenance manifest."""

    expected_keys = set(frame_manifest.frame_keys)
    supplied_keys = set(raw_outputs)
    if supplied_keys != expected_keys:
        raise ProvenanceError(
            "raw output keys must exactly match the frame manifest: "
            f"missing={sorted(expected_keys - supplied_keys)}, "
            f"extra={sorted(supplied_keys - expected_keys)}"
        )
    directory = Path(artifact_dir)
    directory.mkdir(parents=True, exist_ok=True)
    inference_sha = spec.identity_sha256()
    records: list[FrameInferenceRecord] = []
    for sequence_id, frame_id in sorted(expected_keys):
        raw = raw_outputs[(sequence_id, frame_id)]
        if raw.category_count != len(spec.category_names):
            raise ProvenanceError(
                f"frame {sequence_id}/{frame_id} raw category count "
                f"{raw.category_count} != spec {len(spec.category_names)}"
            )
        raw_sha = raw.write(directory)
        records.append(
            FrameInferenceRecord(
                sequence_id=sequence_id,
                frame_id=frame_id,
                raw_output_sha256=raw_sha,
                inference_sha256=inference_sha,
                checkpoint_sha256=spec.checkpoint_sha256,
                decoder_version=spec.decoder_version,
            )
        )
    return QueryProvenanceManifest(
        frame_manifest_sha256=frame_manifest.sha256(),
        records=tuple(records),
    )


@dataclass(frozen=True)
class ProvenanceReport:
    frame_manifest_sha256: str
    provenance_manifest_sha256: str
    frame_count: int
    candidate_count: int
    raw_output_sha256: dict[str, str]

    @property
    def status(self) -> str:
        return "provenance_contract_verified_synthetic"

    @property
    def genuine_model_emission(self) -> bool:
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "rhan-query-provenance-report/v1",
            "frame_manifest_sha256": self.frame_manifest_sha256,
            "provenance_manifest_sha256": self.provenance_manifest_sha256,
            "frame_count": self.frame_count,
            "candidate_count": self.candidate_count,
            "raw_output_sha256": dict(sorted(self.raw_output_sha256.items())),
            "status": self.status,
            "genuine_model_emission": self.genuine_model_emission,
        }


def _candidate_key(candidate: DetectionCandidate) -> tuple[str, str]:
    sequence_id = candidate.sequence_id
    frame_id = candidate.frame_id
    if not isinstance(sequence_id, str) or not sequence_id.strip():
        raise ProvenanceError("candidate sequence_id must be a non-empty string")
    if not isinstance(frame_id, str) or not frame_id.strip():
        raise ProvenanceError("candidate frame_id must be a non-empty string")
    return (sequence_id, frame_id)


def _require_candidate_provenance(candidate: DetectionCandidate) -> None:
    missing = [
        field
        for field in (
            "query_slot",
            "raw_output_sha256",
            "inference_sha256",
            "checkpoint_sha256",
            "config_sha256",
            "decoder_version",
        )
        if getattr(candidate, field) is None
    ]
    if missing:
        raise ProvenanceError(
            f"candidate {candidate.candidate_id!r} is missing provenance fields {missing}"
        )
    slot = candidate.query_slot
    if not isinstance(slot, int) or isinstance(slot, bool):
        raise ProvenanceError(f"candidate query_slot must be an integer, got {slot!r}")
    if not 0 <= slot < QUERY_SLOTS:
        raise ProvenanceError(f"candidate query_slot must be in 0..63, got {slot}")
    _require_sha256(candidate.raw_output_sha256, "candidate raw_output_sha256")
    _require_sha256(candidate.inference_sha256, "candidate inference_sha256")
    _require_sha256(candidate.checkpoint_sha256, "candidate checkpoint_sha256")
    _require_sha256(candidate.config_sha256, "candidate config_sha256")
    _require_nonempty(candidate.decoder_version, "candidate decoder_version")


def verify_query_provenance(
    candidates: Sequence[DetectionCandidate],
    frame_manifest: FrameManifest,
    provenance: QueryProvenanceManifest,
    spec: InferenceSpec,
    artifact_dir: str | Path,
    *,
    expected_frame_manifest_sha256: str | None = None,
    expected_provenance_sha256: str | None = None,
) -> ProvenanceReport:
    """Verify the full 64-query contract or raise :class:`ProvenanceError`.

    The check is fail-closed: every mismatch raises; no partial population is
    accepted.  Supplying ``expected_frame_manifest_sha256`` and
    ``expected_provenance_sha256`` anchors the two manifests to externally
    recorded hashes; the confirmatory entry point requires both.
    """

    if expected_frame_manifest_sha256 is not None:
        frame_manifest.verify_hash(expected_frame_manifest_sha256)
    frame_manifest_sha = frame_manifest.sha256()
    if expected_provenance_sha256 is not None:
        _require_sha256(expected_provenance_sha256, "expected_provenance_sha256")
        actual_provenance_sha = provenance.sha256()
        if actual_provenance_sha != expected_provenance_sha256:
            raise ProvenanceError(
                "provenance manifest hash mismatch: "
                f"{actual_provenance_sha} != {expected_provenance_sha256}"
            )
    if provenance.frame_manifest_sha256 != frame_manifest_sha:
        raise ProvenanceError(
            "provenance manifest does not bind the supplied frame manifest: "
            f"{provenance.frame_manifest_sha256} != {frame_manifest_sha}"
        )

    expected_keys = set(frame_manifest.frame_keys)
    record_by_key = provenance.records_by_key
    if set(record_by_key) != expected_keys:
        raise ProvenanceError(
            "provenance records must exactly match the frame manifest: "
            f"missing={sorted(expected_keys - set(record_by_key))}, "
            f"extra={sorted(set(record_by_key) - expected_keys)}"
        )

    grouped: dict[tuple[str, str], list[DetectionCandidate]] = {
        key: [] for key in expected_keys
    }
    for candidate in candidates:
        key = _candidate_key(candidate)
        if key not in grouped:
            raise ProvenanceError(
                f"candidate {candidate.candidate_id!r} names a frame absent from "
                f"the manifest: {key}"
            )
        grouped[key].append(candidate)

    expected_inference_sha = spec.identity_sha256()
    expected_config_sha = spec.config_sha256()
    directory = Path(artifact_dir)
    artifact_hashes: dict[str, str] = {}
    verified_candidates = 0

    for key in sorted(expected_keys):
        record = record_by_key[key]
        if record.inference_sha256 != expected_inference_sha:
            raise ProvenanceError(
                f"frame {key[0]}/{key[1]} inference hash {record.inference_sha256} "
                f"does not match the supplied inference spec {expected_inference_sha}"
            )
        if record.checkpoint_sha256 != spec.checkpoint_sha256:
            raise ProvenanceError(
                f"frame {key[0]}/{key[1]} checkpoint hash {record.checkpoint_sha256} "
                f"does not match the frozen checkpoint {spec.checkpoint_sha256}"
            )
        if record.decoder_version != spec.decoder_version:
            raise ProvenanceError(
                f"frame {key[0]}/{key[1]} decoder {record.decoder_version!r} does not "
                f"match the declared decoder {spec.decoder_version!r}"
            )

        artifact_path = directory / f"{record.raw_output_sha256}.npz"
        if not artifact_path.is_file():
            raise ProvenanceError(
                f"raw artifact for frame {key[0]}/{key[1]} is missing: {artifact_path}"
            )
        file_sha = sha256_bytes(artifact_path.read_bytes())
        if file_sha != record.raw_output_sha256:
            raise ProvenanceError(
                f"raw artifact {artifact_path.name} content hash {file_sha} does not "
                f"match the declared {record.raw_output_sha256}"
            )
        raw = RawFrameOutput.from_npz(artifact_path)
        if raw.sha256() != record.raw_output_sha256:
            raise ProvenanceError(
                f"raw artifact {artifact_path.name} canonical array hash "
                f"{raw.sha256()} does not match the declared "
                f"{record.raw_output_sha256}"
            )
        if raw.category_count != len(spec.category_names):
            raise ProvenanceError(
                f"raw artifact {artifact_path.name} has {raw.category_count} categories, "
                f"spec declares {len(spec.category_names)}"
            )

        frame_candidates = grouped[key]
        if len(frame_candidates) != QUERY_SLOTS:
            raise ProvenanceError(
                f"frame {key[0]}/{key[1]} has {len(frame_candidates)} candidates; "
                f"the contract requires exactly {QUERY_SLOTS}"
            )
        slots = [candidate.query_slot for candidate in frame_candidates]
        if any(
            not isinstance(slot, int) or isinstance(slot, bool)
            for slot in slots
        ):
            raise ProvenanceError(
                f"frame {key[0]}/{key[1]} has a non-integer query slot"
            )
        if len(set(slots)) != QUERY_SLOTS or set(slots) != set(range(QUERY_SLOTS)):
            missing = sorted(set(range(QUERY_SLOTS)) - set(slots))
            duplicates = sorted({slot for slot in slots if slots.count(slot) > 1})
            raise ProvenanceError(
                f"frame {key[0]}/{key[1]} query slots are not exactly 0..63: "
                f"missing={missing}, duplicate={duplicates}"
            )

        by_slot = {candidate.query_slot: candidate for candidate in frame_candidates}
        for slot in range(QUERY_SLOTS):
            candidate = by_slot[slot]
            _require_candidate_provenance(candidate)
            if candidate.sequence_id != key[0] or candidate.frame_id != key[1]:
                raise ProvenanceError(
                    f"candidate {candidate.candidate_id!r} names "
                    f"{candidate.sequence_id}/{candidate.frame_id}, expected "
                    f"{key[0]}/{key[1]} (cross-frame reassignment)"
                )
            if candidate.raw_output_sha256 != record.raw_output_sha256:
                raise ProvenanceError(
                    f"candidate {candidate.candidate_id!r} raw hash "
                    f"{candidate.raw_output_sha256} does not match the frame record "
                    f"{record.raw_output_sha256}"
                )
            if candidate.inference_sha256 != expected_inference_sha:
                raise ProvenanceError(
                    f"candidate {candidate.candidate_id!r} inference hash mismatch"
                )
            if candidate.checkpoint_sha256 != spec.checkpoint_sha256:
                raise ProvenanceError(
                    f"candidate {candidate.candidate_id!r} checkpoint hash mismatch"
                )
            if candidate.config_sha256 != expected_config_sha:
                raise ProvenanceError(
                    f"candidate {candidate.candidate_id!r} config hash mismatch"
                )
            if candidate.decoder_version != spec.decoder_version:
                raise ProvenanceError(
                    f"candidate {candidate.candidate_id!r} decoder version mismatch"
                )
            decoded = decode_query(raw, slot, spec)
            if candidate.box.to_tuple() != decoded.box.to_tuple():
                raise ProvenanceError(
                    f"candidate {candidate.candidate_id!r} box is not the decoded raw "
                    f"box for slot {slot}"
                )
            if float(candidate.score) != decoded.score:
                raise ProvenanceError(
                    f"candidate {candidate.candidate_id!r} score is not the decoded raw "
                    f"score for slot {slot}"
                )
            if candidate.category != decoded.category:
                raise ProvenanceError(
                    f"candidate {candidate.candidate_id!r} category is not the decoded "
                    f"raw category for slot {slot}"
                )
            verified_candidates += 1

        artifact_hashes[f"{key[0]}/{key[1]}"] = record.raw_output_sha256

    return ProvenanceReport(
        frame_manifest_sha256=frame_manifest_sha,
        provenance_manifest_sha256=provenance.sha256(),
        frame_count=len(expected_keys),
        candidate_count=verified_candidates,
        raw_output_sha256=artifact_hashes,
    )
