"""Serialization primitives: canonical JSON, atomic writes, NPZ, checkpoints."""

from rhan_atlas.serialization.canonical import (
    atomic_write_bytes,
    atomic_write_json,
    canonical_json_bytes,
    canonical_json_text,
    iter_jsonl,
    jsonable,
    read_json,
    read_json_bytes,
    sha256_bytes,
    sha256_canonical,
    write_jsonl_line,
)
from rhan_atlas.serialization.checkpoint import (
    arrays_sha256,
    atomic_write_npz,
    load_checkpoint,
    npz_bytes,
    read_npz,
    write_checkpoint,
)


def load(path):
    """Load JSON by default, or an NPZ mapping for a ``.npz`` path."""

    from pathlib import Path

    if Path(path).suffix.lower() == ".npz":
        return read_npz(path)
    return read_json(path)


__all__ = [
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_npz",
    "arrays_sha256",
    "canonical_json_bytes",
    "canonical_json_text",
    "iter_jsonl",
    "jsonable",
    "load_checkpoint",
    "npz_bytes",
    "read_json",
    "read_json_bytes",
    "read_npz",
    "sha256_bytes",
    "sha256_canonical",
    "write_checkpoint",
    "write_jsonl_line",
    "load",
]
