"""Atomic, deterministic NPZ and checkpoint I/O.

The standard ``numpy.savez`` writer stamps the current time into the zip
container, so two identical arrays can produce different bytes.  This module
writes zip members with a fixed timestamp and sorted names so repeated writes
are byte-stable.  Arrays are stored little-endian with explicit dtypes.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from rhan_atlas.serialization.canonical import (
    atomic_write_bytes,
    atomic_write_json,
    canonical_json_bytes,
    read_json,
    sha256_bytes,
    sha256_canonical,
)

_FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)


def _little_endian(array: np.ndarray) -> np.ndarray:
    if array.dtype.byteorder == ">":
        return array.astype(array.dtype.newbyteorder("<"), copy=False)
    return array


def _array_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, _little_endian(array), allow_pickle=False)
    return buffer.getvalue()


def npz_bytes(arrays: Mapping[str, np.ndarray]) -> bytes:
    """Return deterministic NPZ bytes for a mapping of arrays."""

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(arrays):
            if not name or "/" in name or "\\" in name:
                raise ValueError(f"invalid array name: {name!r}")
            info = zipfile.ZipInfo(filename=f"{name}.npy", date_time=_FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o600 << 16
            archive.writestr(info, _array_bytes(np.asarray(arrays[name])))
    return buffer.getvalue()


def atomic_write_npz(path: str | Path, arrays: Mapping[str, np.ndarray]) -> bytes:
    data = npz_bytes(arrays)
    atomic_write_bytes(path, data)
    return data


def read_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in sorted(archive.files)}


def arrays_sha256(arrays: Mapping[str, np.ndarray]) -> str:
    return sha256_bytes(npz_bytes(arrays))


def write_checkpoint(
    base_path: str | Path,
    header: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Write ``base_path.npz`` (if arrays exist) and ``base_path.json`` atomically.

    The header records the array bytes hash and a content hash over the header
    plus array hash.  ``load_checkpoint`` refuses a mismatch.
    """

    base = Path(base_path)
    array_map = dict(arrays or {})
    array_names = sorted(array_map)
    array_hash = arrays_sha256(array_map) if array_map else sha256_bytes(b"")
    payload = {
        "header": dict(header),
        "arrays": array_names,
        "arrays_sha256": array_hash,
        "npz_path": f"{base.name}.npz" if array_map else None,
    }
    content_sha256 = sha256_canonical(payload)
    manifest = {**payload, "content_sha256": content_sha256}
    if array_map:
        atomic_write_npz(base.with_suffix(".npz"), array_map)
    atomic_write_json(base.with_suffix(".json"), manifest)
    return manifest


def load_checkpoint(base_path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load and verify a checkpoint; raise ``ValueError`` on hash mismatch."""

    base = Path(base_path)
    manifest = read_json(base.with_suffix(".json"))
    if not isinstance(manifest, dict) or "content_sha256" not in manifest:
        raise ValueError("checkpoint manifest missing content_sha256")
    expected = manifest["content_sha256"]
    payload = {k: v for k, v in manifest.items() if k != "content_sha256"}
    if sha256_canonical(payload) != expected:
        raise ValueError("checkpoint header hash mismatch")
    arrays: dict[str, np.ndarray] = {}
    if manifest.get("npz_path"):
        arrays = read_npz(base.with_suffix(".npz"))
        if sorted(arrays) != manifest.get("arrays", []):
            raise ValueError("checkpoint array set mismatch")
        if arrays_sha256(arrays) != manifest.get("arrays_sha256"):
            raise ValueError("checkpoint array hash mismatch")
    return manifest["header"], arrays


def canonical_manifest_bytes(value: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(value)
