"""Small causal testbed world: a hidden SCM that can be observed and intervened on.  The engine only ever calls ``sample``."""
from __future__ import annotations

from typing import Mapping

import numpy as np

from ..causal.scm import SCM


class CausalSandbox:
    def __init__(self, truth: SCM):
        self.__truth = truth                       # hidden from the engine; ``truth_id`` is for the evaluation harness only

    def sample(self, do: Mapping[str, int], n: int, rng: np.random.Generator) -> np.ndarray:
        return self.__truth.sample_counts(do, n, rng)

    def outcome_space(self):
        return self.__truth.outcome_space()

    def observed(self):
        return self.__truth.observed

    def truth_id(self) -> str:
        return self.__truth.hid
