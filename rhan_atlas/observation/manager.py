"""Observation commit, canonical content hashes, and immutable store."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rhan_atlas.contracts import ObservationRecord
from rhan_atlas.errors import IntegrityError, SchemaError, ValidationError
from rhan_atlas.serialization.canonical import (
    canonical_json_bytes,
    iter_jsonl,
    sha256_bytes,
    sha256_canonical,
    write_jsonl_line,
)

RHAN_NAMESPACE = uuid.UUID("6f1d4e50-6f7d-4f0e-9e4d-2f9e8c1a7b31")
SCHEMA_VERSION = "1.0"
CANONICAL_PIXEL_CHANNELS = 3


def compute_payload_sha256(raw: bytes) -> str:
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise TypeError("raw observation must be bytes")
    return sha256_bytes(bytes(raw))


def _rgb_pixels(pixels: Any) -> np.ndarray:
    """Return decoded RGB uint8 pixels with alpha/exif normalization by caller."""

    if isinstance(pixels, np.ndarray):
        array = pixels
    else:
        try:
            from PIL import Image  # type: ignore
        except ImportError as exc:
            raise ValidationError("Pillow is required to hash a non-ndarray image") from exc
        if not isinstance(pixels, Image.Image):
            raise TypeError("pixels must be a numpy array or PIL image")
        array = np.asarray(pixels.convert("RGB"))
    array = np.asarray(array)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValidationError("canonical pixels must have shape (H, W, 3) or (H, W, 4)")
    if array.shape[2] == 4:
        array = array[:, :, :3]
    if array.shape[0] <= 0 or array.shape[1] <= 0:
        raise ValidationError("canonical pixels must be non-empty")
    if array.dtype != np.uint8:
        if np.issubdtype(array.dtype, np.floating):
            raise ValidationError("floating-point pixels require an explicit 8-bit quantization")
        array = array.astype(np.uint8, copy=False)
    return np.ascontiguousarray(array, dtype=np.uint8)


def compute_content_sha256(pixels: Any) -> str:
    """SHA-256 over ``f"{H}x{W}x3|" + pixels.tobytes()``.

    This is decoded-pixel identity, not visual identity.  The caller is
    responsible for applying the declared EXIF/ICC normalization before calling.
    """

    array = _rgb_pixels(pixels)
    height, width, _ = array.shape
    digest = hashlib.sha256()
    digest.update(f"{height}x{width}x{CANONICAL_PIXEL_CHANNELS}|".encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _deterministic_uuid(label: str) -> str:
    return str(uuid.uuid5(RHAN_NAMESPACE, label))


_REQUIRED_METADATA = (
    "acquisition_id",
    "capture_start_ns",
    "capture_end_ns",
    "source",
    "sensor_id",
    "session_id",
    "modality",
    "camera",
    "coordinate_frame",
    "quality",
    "reliability",
    "provenance_confidence",
    "provenance_group",
    "trusted_provenance",
    "encoder_version",
    "relationships",
    "unknown_fields",
    "task_context",
)


class ObservationManager:
    """Commit raw bytes into an immutable ``ObservationRecord`` and store it."""

    def __init__(self, store: "ObservationStore | None" = None):
        self.store = store

    def commit(self, raw: bytes, metadata: Mapping[str, Any]) -> ObservationRecord:
        if not isinstance(metadata, Mapping):
            raise SchemaError("observation metadata must be a mapping")
        meta = dict(metadata)
        pixels = meta.pop("pixels", None)
        supplied_content_hash = meta.pop("content_sha256", None)
        supplied_payload_hash = meta.pop("payload_sha256", None)

        payload_sha256 = compute_payload_sha256(raw)
        if supplied_payload_hash is not None and supplied_payload_hash != payload_sha256:
            raise IntegrityError("supplied payload_sha256 does not match received bytes")

        if supplied_content_hash is None:
            if pixels is None:
                raise ValidationError(
                    "commit requires decoded RGB pixels or an explicit content_sha256"
                )
            content_sha256 = compute_content_sha256(pixels)
        else:
            if not isinstance(supplied_content_hash, str) or len(supplied_content_hash) != 64:
                raise ValidationError("content_sha256 must be a 64-character hex string")
            try:
                int(supplied_content_hash, 16)
            except ValueError as exc:
                raise ValidationError("content_sha256 must be hexadecimal") from exc
            content_sha256 = supplied_content_hash
            if pixels is not None and compute_content_sha256(pixels) != content_sha256:
                raise IntegrityError("supplied content_sha256 does not match decoded pixels")

        missing = [key for key in _REQUIRED_METADATA if key not in meta]
        if missing:
            raise SchemaError(f"missing observation metadata: {', '.join(sorted(missing))}")

        if meta["capture_end_ns"] < meta["capture_start_ns"]:
            raise ValidationError("capture_end_ns must not precede capture_start_ns")

        acquisition_id = meta["acquisition_id"]
        if acquisition_id is not None:
            try:
                uuid.UUID(acquisition_id)
            except (ValueError, TypeError) as exc:
                raise ValidationError("acquisition_id must be a UUID") from exc

        observation_id = meta.pop("observation_id", None)
        if observation_id is None:
            identity = {
                "payload_sha256": payload_sha256,
                "content_sha256": content_sha256,
                "acquisition_id": acquisition_id,
                "capture_start_ns": meta["capture_start_ns"],
                "capture_end_ns": meta["capture_end_ns"],
                "sensor_id": meta["sensor_id"],
                "session_id": meta["session_id"],
                "modality": meta["modality"],
            }
            observation_id = _deterministic_uuid(
                "observation|" + sha256_canonical(identity)
            )
        else:
            try:
                uuid.UUID(observation_id)
            except (ValueError, TypeError) as exc:
                raise ValidationError("observation_id must be a UUID") from exc

        ingestion_id = meta.pop("ingestion_id", None)
        if ingestion_id is None:
            ingestion_id = _deterministic_uuid(
                "ingestion|" + observation_id + "|" + payload_sha256
            )
        else:
            try:
                uuid.UUID(ingestion_id)
            except (ValueError, TypeError) as exc:
                raise ValidationError("ingestion_id must be a UUID") from exc

        schema_version = meta.pop("schema_version", SCHEMA_VERSION)
        if schema_version != SCHEMA_VERSION:
            raise SchemaError(f"unsupported observation schema_version: {schema_version!r}")

        record = ObservationRecord(
            observation_id=observation_id,
            ingestion_id=ingestion_id,
            schema_version=schema_version,
            payload_sha256=payload_sha256,
            content_sha256=content_sha256,
            acquisition_id=acquisition_id,
            capture_start_ns=meta["capture_start_ns"],
            capture_end_ns=meta["capture_end_ns"],
            source=meta["source"],
            sensor_id=meta["sensor_id"],
            session_id=meta["session_id"],
            modality=meta["modality"],
            camera=meta["camera"],
            coordinate_frame=meta["coordinate_frame"],
            quality=meta["quality"],
            reliability=meta["reliability"],
            provenance_confidence=meta["provenance_confidence"],
            provenance_group=meta["provenance_group"],
            trusted_provenance=meta["trusted_provenance"],
            encoder_version=meta["encoder_version"],
            relationships=meta["relationships"],
            unknown_fields=meta["unknown_fields"],
            task_context=meta["task_context"],
        )
        if self.store is not None:
            self.store.append(record)
        return record


class ObservationStore:
    """Append-only observation store protocol/base."""

    def append(self, record: ObservationRecord) -> ObservationRecord:
        raise NotImplementedError

    def get(self, observation_id: str) -> ObservationRecord | None:
        raise NotImplementedError

    def all(self) -> tuple[ObservationRecord, ...]:
        raise NotImplementedError


class InMemoryObservationStore(ObservationStore):
    def __init__(self, records: Iterable[ObservationRecord] = ()):
        self._records: dict[str, ObservationRecord] = {}
        for record in records:
            self.append(record)

    def append(self, record: ObservationRecord) -> ObservationRecord:
        if not isinstance(record, ObservationRecord):
            raise SchemaError("store accepts ObservationRecord instances")
        existing = self._records.get(record.observation_id)
        if existing is not None:
            if existing.canonical_bytes() == record.canonical_bytes():
                return existing
            raise IntegrityError(
                f"observation_id {record.observation_id!r} already exists with different content"
            )
        self._records[record.observation_id] = record
        return record

    def get(self, observation_id: str) -> ObservationRecord | None:
        return self._records.get(observation_id)

    def all(self) -> tuple[ObservationRecord, ...]:
        return tuple(self._records[key] for key in sorted(self._records))


class JsonObservationStore(ObservationStore):
    """Append-only canonical JSONL observation store."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, ObservationRecord] = {}
        if self.path.exists():
            for raw in iter_jsonl(self.path):
                record = ObservationRecord.from_dict(raw)
                self._insert_loaded(record)

    def _insert_loaded(self, record: ObservationRecord) -> None:
        existing = self._records.get(record.observation_id)
        if existing is not None and existing.canonical_bytes() != record.canonical_bytes():
            raise IntegrityError(f"conflicting duplicate observation {record.observation_id!r}")
        self._records[record.observation_id] = record

    def append(self, record: ObservationRecord) -> ObservationRecord:
        if not isinstance(record, ObservationRecord):
            raise SchemaError("store accepts ObservationRecord instances")
        existing = self._records.get(record.observation_id)
        if existing is not None:
            if existing.canonical_bytes() == record.canonical_bytes():
                return existing
            raise IntegrityError(
                f"observation_id {record.observation_id!r} already exists with different content"
            )
        with self.path.open("ab") as handle:
            write_jsonl_line(handle, record.to_dict())
        self._records[record.observation_id] = record
        return record

    def get(self, observation_id: str) -> ObservationRecord | None:
        return self._records.get(observation_id)

    def all(self) -> tuple[ObservationRecord, ...]:
        return tuple(self._records[key] for key in sorted(self._records))
