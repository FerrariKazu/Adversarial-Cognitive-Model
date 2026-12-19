"""WP06 play-data sampler: (state, action, next-state) windows from UNLABELLED play sequences.

The sampler has no ``labels`` argument at all, so labels cannot be read.  TRAIN-only use is enforced by
checking the caller's ``role`` AND verifying that every requested row index is inside the TRAIN part,
supplied either as a partition mapping (``parts``) or as an explicit ``allowed_rows`` array.  Any other role
or any out-of-part row raises ``LeakageError``.
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np

from ..core.errors import LeakageError
from ..core.provenance import SplitRole
from .data import Windows, make_windows

PlayWindows = Windows


def _resolve_allowed(seq_ids: Sequence[str], parts: Optional[Mapping], allowed_rows: Optional[Sequence[int]]) -> set:
    if allowed_rows is not None:
        return set(int(i) for i in allowed_rows)
    if parts is not None:
        train = parts.get(SplitRole.TRAIN) if SplitRole.TRAIN in parts else parts.get(SplitRole.TRAIN.value)
        if train is None:
            raise LeakageError("parts contains no TRAIN partition")
        train_seqs = set(map(str, train))
        return {i for i, s in enumerate(seq_ids) if str(s) in train_seqs}
    raise LeakageError("TRAIN-only verification requires allowed_rows or parts (no unverified row access)")


class PlayDataSampler:
    def __init__(self, history: int = 4, max_ahead: int = 2, min_history: int = 1, drop_prob: float = 0.0,
                 stride: int = 1, dt_scale: float = 10.0, seed: int = 0):
        self.history, self.max_ahead, self.min_history = history, max_ahead, min_history
        self.drop_prob, self.stride, self.dt_scale, self.seed = drop_prob, stride, dt_scale, seed

    def sample(self, features, poses, visibility, seq_ids, frame_ids, rows, *, actions=None,
               role: SplitRole = SplitRole.TRAIN, parts: Optional[Mapping] = None,
               allowed_rows: Optional[Sequence[int]] = None) -> PlayWindows:
        if role != SplitRole.TRAIN:
            raise LeakageError(f"play-data sampler is TRAIN-only; got role={role}")
        rows_arr = np.asarray(rows, dtype=np.int64)
        allowed = _resolve_allowed(seq_ids, parts, allowed_rows)
        bad = sorted({int(r) for r in rows_arr if int(r) not in allowed})
        if bad:
            raise LeakageError(f"play-data sampler got {len(bad)} row(s) outside the TRAIN part, e.g. {bad[:5]}")
        return make_windows(features, poses, visibility, seq_ids, frame_ids, rows_arr, history=self.history,
                            max_ahead=self.max_ahead, min_history=self.min_history, drop_prob=self.drop_prob,
                            stride=self.stride, dt_scale=self.dt_scale, seed=self.seed, actions=actions)


def make_play_windows(features, poses, visibility, seq_ids, frame_ids, rows, *, actions=None,
                      history: int = 4, max_ahead: int = 2, min_history: int = 1, drop_prob: float = 0.0,
                      stride: int = 1, dt_scale: float = 10.0, seed: int = 0,
                      role: SplitRole = SplitRole.TRAIN, parts: Optional[Mapping] = None,
                      allowed_rows: Optional[Sequence[int]] = None) -> PlayWindows:
    """Same contract as ``PlayDataSampler.sample``; no ``labels`` parameter exists."""
    return PlayDataSampler(history, max_ahead, min_history, drop_prob, stride, dt_scale, seed).sample(
        features, poses, visibility, seq_ids, frame_ids, rows, actions=actions, role=role, parts=parts,
        allowed_rows=allowed_rows)
