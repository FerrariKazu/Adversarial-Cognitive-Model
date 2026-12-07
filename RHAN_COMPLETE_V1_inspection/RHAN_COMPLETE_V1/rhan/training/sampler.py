"""Deterministic, resumable, rank-aware batch sampler.

Epoch permutation = f(seed, epoch) only, so position (epoch, batch_in_epoch) fully determines the
remaining data order: a resumed run sees exactly the batches an uninterrupted run would have seen.
"""
from __future__ import annotations

from typing import Dict, Iterator, List

import numpy as np

from ..core.seed import derive_seed


class ResumableBatchSampler:
    def __init__(self, n: int, batch_size: int, seed: int = 0, rank: int = 0, world: int = 1, drop_last: bool = True):
        if n < batch_size * world and drop_last:
            raise ValueError(f"dataset of {n} cannot fill a global batch of {batch_size * world}")
        self.n, self.bs, self.seed, self.rank, self.world, self.drop_last = n, batch_size, seed, rank, world, drop_last
        self.epoch = 0
        self.batch_in_epoch = 0

    @property
    def batches_per_epoch(self) -> int:
        g = self.bs * self.world
        return self.n // g if self.drop_last else -(-self.n // g)

    def permutation(self, epoch: int) -> np.ndarray:
        return np.random.default_rng(derive_seed("epoch-perm", self.seed, epoch)).permutation(self.n)

    def batch_indices(self, epoch: int, b: int) -> List[int]:
        g = self.bs * self.world
        perm = self.permutation(epoch)
        glob = perm[b * g:(b + 1) * g]
        return glob[self.rank::self.world].tolist()

    def __iter__(self) -> Iterator[List[int]]:
        """Yield micro-batches from the current position, advancing the position."""
        while True:
            if self.batch_in_epoch >= self.batches_per_epoch:
                self.epoch += 1
                self.batch_in_epoch = 0
            idx = self.batch_indices(self.epoch, self.batch_in_epoch)
            self.batch_in_epoch += 1
            yield idx

    def state_dict(self) -> Dict[str, int]:
        return {"epoch": self.epoch, "batch_in_epoch": self.batch_in_epoch, "seed": self.seed, "n": self.n,
                "bs": self.bs, "world": self.world}

    def load_state_dict(self, st: Dict[str, int]) -> None:
        for k, mine in (("seed", self.seed), ("n", self.n), ("bs", self.bs)):
            if st[k] != mine:
                raise ValueError(f"sampler mismatch on {k}: checkpoint {st[k]} vs now {mine}")
        # a different world size changes per-rank slices but not the global order; we require equality for exactness
        if st["world"] != self.world:
            raise ValueError(f"checkpoint was written with world={st['world']}, resuming with world={self.world}")
        self.epoch, self.batch_in_epoch = st["epoch"], st["batch_in_epoch"]
