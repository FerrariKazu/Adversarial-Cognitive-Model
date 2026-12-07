"""Image-content hash binding.

Two hash kinds are supported and always declared in the record:
  file_bytes         sha256 of the exact encoded file (jpg/png) bytes
  decoded_rgb_uint8  sha256("HxWx3|" + raw bytes) of the decoded uint8 RGB array (video frames)
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Optional, Tuple, Union

import numpy as np

from ..core.errors import IntegrityError
from ..core.types import ObservationMeta


def hash_file_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_decoded_rgb(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError("decoded hash requires uint8 HxWx3 array")
    h = hashlib.sha256()
    h.update(f"{a.shape[0]}x{a.shape[1]}x3|".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def hash_image_path(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_binding(meta: ObservationMeta, *, image_bytes: Optional[bytes] = None,
                   image_array: Optional[np.ndarray] = None) -> None:
    """Raise IntegrityError unless the supplied bytes/array hash to ``meta.image_sha256``."""
    if meta.hash_kind == "file_bytes":
        if image_bytes is None:
            raise IntegrityError("file_bytes binding requires the encoded image bytes")
        got = hash_file_bytes(image_bytes)
    elif meta.hash_kind == "decoded_rgb_uint8":
        if image_array is None:
            raise IntegrityError("decoded_rgb_uint8 binding requires the decoded array")
        got = hash_decoded_rgb(image_array)
    else:
        raise IntegrityError(f"unknown hash_kind {meta.hash_kind!r}")
    if got != meta.image_sha256:
        raise IntegrityError(f"image hash mismatch for {meta.sequence_id}/{meta.frame_id}: recorded "
                             f"{meta.image_sha256[:12]}… actual {got[:12]}…")


#: resolver returns (bytes or None, array or None) for a record; used for audit-time re-verification
ImageResolver = Callable[[ObservationMeta], Tuple[Optional[bytes], Optional[np.ndarray]]]


def path_resolver(root: Union[str, Path], key: str = "path") -> ImageResolver:
    root = Path(root)

    def _r(meta: ObservationMeta):
        p = meta.extra.get(key)
        if p is None:
            return None, None
        fp = root / p
        return (fp.read_bytes() if fp.exists() else None), None
    return _r
