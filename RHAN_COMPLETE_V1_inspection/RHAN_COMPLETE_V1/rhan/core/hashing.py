"""Canonical serialisation and hashing.

Two different guarantees are provided and must not be confused:

* ``sha256_*`` / hash chains detect *accidental* corruption and (when an external anchor is
  kept elsewhere) truncation.
* ``hmac_sha256`` with a secret key is *authentication*: without the key an adversary cannot
  recompute valid MACs, so re-chaining is detected.  A plain hash chain stored next to the data
  it protects does NOT authenticate anything.
"""
from __future__ import annotations

import enum
import hashlib
import hmac
import json
import math
import os
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Iterable, Union

import numpy as np

FLOAT_DECIMALS = 8


def _canon(obj: Any) -> Any:
    """Convert to a JSON-able structure with deterministic floats/ordering."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        if math.isnan(x):
            return "NaN"
        if math.isinf(x):
            return "Infinity" if x > 0 else "-Infinity"
        r = round(x, FLOAT_DECIMALS)
        return 0.0 if r == 0 else r  # normalise -0.0
    if isinstance(obj, np.ndarray):
        return {"__nd__": list(obj.shape), "v": [_canon(v) for v in obj.reshape(-1).tolist()]}
    if isinstance(obj, bytes):
        return {"__b__": hashlib.sha256(obj).hexdigest()}
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _canon(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, dict):
        return {str(k): _canon(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canon(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_canon(v) for v in obj)
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "to_dict"):
        return _canon(obj.to_dict())
    raise TypeError(f"cannot canonicalise {type(obj)!r}")


def canonical_json(obj: Any) -> str:
    return json.dumps(_canon(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_obj(obj: Any) -> str:
    return sha256_bytes(canonical_json(obj).encode("utf-8"))


def sha256_file(path: Union[str, Path], chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    """Hash of dtype, shape and C-contiguous bytes (bit-exact)."""
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def hmac_sha256(key: bytes, msg: str) -> str:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).hexdigest()


def constant_time_eq(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode(), b.encode())


def atomic_write_bytes(path: Union[str, Path], data: bytes, fsync: bool = True) -> None:
    """Write via temp file + rename so a reader never sees a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        if fsync:
            os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_text(path: Union[str, Path], text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def merkle_root(hashes: Iterable[str]) -> str:
    level = [bytes.fromhex(h) for h in hashes]
    if not level:
        return sha256_bytes(b"")
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [hashlib.sha256(level[i] + level[i + 1]).digest() for i in range(0, len(level), 2)]
    return level[0].hex()
