"""Canonical JSON and deterministic hashing.

Canonical JSON is UTF-8, key-sorted, compact, and rejects NaN/Infinity.  It is
the byte representation used for record hashes, audit hashes, and content
addresses.  The pretty-printed form is never hashed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Iterable


def jsonable(value: Any) -> Any:
    """Convert contracts, mappings, tuples, and paths into plain JSON values."""

    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return [jsonable(v) for v in sorted(value, key=repr)]
    if isinstance(value, Path):
        return str(value)
    return value


def canonical_json_bytes(value: Any) -> bytes:
    """Return canonical UTF-8 JSON bytes.

    ``allow_nan=False`` is deliberate: non-finite values are not portable JSON
    and must be represented explicitly by the owning contract (for example as a
    null unknown value), not silently serialized as ``Infinity``.
    """

    text = json.dumps(
        jsonable(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8")


def canonical_json_text(value: Any) -> str:
    return canonical_json_bytes(value).decode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_canonical(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """Write bytes to ``path`` atomically using a same-directory temp file."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
        try:
            dir_fd = os.open(target.parent, os.O_RDONLY)
        except OSError:
            dir_fd = None
        if dir_fd is not None:
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def atomic_write_json(path: str | Path, value: Any, *, pretty: bool = False) -> bytes:
    """Atomically write canonical JSON and return the exact bytes written."""

    if pretty:
        data = (
            json.dumps(jsonable(value), sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
            + "\n"
        ).encode("utf-8")
    else:
        data = canonical_json_bytes(value)
    atomic_write_bytes(path, data)
    return data


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_json_bytes(path: str | Path) -> bytes:
    return Path(path).read_bytes()


def write_jsonl_line(handle: Any, value: Any) -> bytes:
    """Write one canonical JSON line and return the encoded line."""

    data = canonical_json_bytes(value) + b"\n"
    handle.write(data)
    handle.flush()
    os.fsync(handle.fileno())
    return data


def iter_jsonl(path: str | Path) -> Iterable[Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at line {line_number}: {exc.msg}") from exc
