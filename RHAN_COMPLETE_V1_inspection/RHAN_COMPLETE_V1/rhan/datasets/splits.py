"""Sequence-disjoint, deterministic, stratified partitions (train / dev / calib / test).

IMPORTANT scientific limit (carried into every claim): the unit of separation is the *capture
sequence*. CO3D contains several sequences of visually similar or identical physical instances; a
sequence-disjoint split therefore does NOT guarantee physical-instance disjointness. Claims built on
these splits must say "sequence-disjoint", never "instance-disjoint".
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Sequence

import numpy as np

from ..core.errors import LeakageError
from ..core.hashing import sha256_obj
from ..core.provenance import SplitRole
from ..core.seed import derive_seed

DEFAULT_FRACTIONS = {SplitRole.TRAIN: 0.60, SplitRole.DEV: 0.15, SplitRole.CALIB: 0.10, SplitRole.TEST: 0.15}


def stratified_partition(seq_to_class: Mapping[str, str], salt: str = "rhan-v1",
                         fractions: Mapping[SplitRole, float] = DEFAULT_FRACTIONS) -> Dict[SplitRole, List[str]]:
    """Per class: order sequences by hash(salt, seq) and cut by fractions (at least 1 per role if n>=4)."""
    roles = list(fractions)
    out: Dict[SplitRole, List[str]] = {r: [] for r in roles}
    by_class: Dict[str, List[str]] = {}
    for s, c in seq_to_class.items():
        by_class.setdefault(c, []).append(s)
    for c, seqs in sorted(by_class.items()):
        seqs = sorted(seqs, key=lambda s: derive_seed(salt, c, s))
        n = len(seqs)
        counts = [int(round(fractions[r] * n)) for r in roles]
        if n >= 2 * len(roles):
            counts = [max(1, k) for k in counts]
        counts[0] = max(0, n - sum(counts[1:]))
        i = 0
        for r, k in zip(roles, counts):
            out[r].extend(seqs[i:i + k])
            i += k
    return out


def check_disjoint(parts: Mapping[SplitRole, Sequence[str]]) -> None:
    seen: Dict[str, SplitRole] = {}
    for r, seqs in parts.items():
        for s in seqs:
            if s in seen and seen[s] != r:
                raise LeakageError(f"sequence {s!r} appears in both {seen[s].value} and {r.value}")
            seen[s] = r


def partition_hash(parts: Mapping[SplitRole, Sequence[str]]) -> str:
    return sha256_obj({r.value: sorted(s) for r, s in parts.items()})[:16]


def role_of(parts: Mapping[SplitRole, Sequence[str]]) -> Dict[str, SplitRole]:
    return {s: r for r, seqs in parts.items() for s in seqs}


def indices_for(seq_ids: Sequence[str], parts: Mapping[SplitRole, Sequence[str]], role: SplitRole) -> np.ndarray:
    keep = set(parts[role])
    return np.array([i for i, s in enumerate(seq_ids) if s in keep], dtype=np.int64)
