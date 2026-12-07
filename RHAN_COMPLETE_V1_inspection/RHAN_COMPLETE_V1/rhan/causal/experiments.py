"""Experiments, outcomes and executors.

``regime`` is DERIVED from ``do`` (empty -> observational), never user-set, so observational data cannot be passed off as interventional.
An executor returns an ``Outcome`` tagged with its provenance (SIMULATED for the sandbox).  ``RealWorldExecutor`` is an interface stub:
this package never intervenes on a physical system; any OBSERVED executor additionally needs explicit per-experiment approval
(``CEEEngine.execute(..., approver=...)``) and a log constructed to admit OBSERVED outcomes.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from ..core.hashing import sha256_obj
from ..core.provenance import Provenance
from ..core.seed import derive_seed


@dataclass(frozen=True)
class Experiment:
    eid: str
    do: Tuple[Tuple[str, int], ...] = ()
    n: int = 10
    cost: float = 1.0

    def __post_init__(self):
        if self.n < 1 or self.cost <= 0:
            raise ValueError("an experiment needs n >= 1 samples and a positive cost")
        if list(self.do) != sorted(self.do):
            object.__setattr__(self, "do", tuple(sorted(self.do)))

    @property
    def regime(self) -> str:
        return "interventional" if self.do else "observational"

    def do_dict(self) -> Dict[str, int]:
        return dict(self.do)


def observe(n: int = 10, cost: float = 1.0, eid: str = "obs") -> Experiment:
    return Experiment(eid, (), n, cost)


def do(var: str, val: int, n: int = 10, cost: float = 1.0) -> Experiment:
    return Experiment(f"do({var}={val})", ((var, val),), n, cost)


@dataclass(frozen=True)
class Outcome:
    eid: str
    do: Tuple[Tuple[str, int], ...]
    n: int
    counts: Tuple[int, ...]                 # over the observed-assignment space, in ``SCM.outcome_space()`` order
    provenance: Provenance
    executor_id: str
    seed: int
    index: int                              # position in the engine's experiment sequence

    @property
    def regime(self) -> str:
        return "interventional" if self.do else "observational"

    def digest(self) -> str:
        return sha256_obj({"eid": self.eid, "do": list(self.do), "n": self.n, "counts": list(self.counts), "prov": self.provenance.value,
                           "ex": self.executor_id, "seed": self.seed, "i": self.index})[:20]


class ExecutorInterface(ABC):
    id: str
    provenance: Provenance

    @abstractmethod
    def run(self, experiment: Experiment, index: int) -> Outcome: ...

    def observed(self) -> Optional[Tuple[str, ...]]:
        """Names of the observed variables, in the canonical (sorted) cell order of the counts it returns; None if unknown."""
        return None


class SimulatorExecutor(ExecutorInterface):
    """Runs experiments on a ``CausalSandbox`` (a hidden SCM).  The engine never sees the sandbox's truth."""
    provenance = Provenance.SIMULATED

    def __init__(self, sandbox, seed: int = 0, executor_id: str = "sandbox"):
        self._sandbox, self.seed, self.id = sandbox, seed, executor_id

    def run(self, experiment: Experiment, index: int) -> Outcome:
        s = derive_seed("cee-exec", self.id, self.seed, index)
        counts = self._sandbox.sample(experiment.do_dict(), experiment.n, np.random.default_rng(s))
        return Outcome(experiment.eid, experiment.do, experiment.n, tuple(int(c) for c in counts), self.provenance, self.id, s, index)

    def observed(self) -> Tuple[str, ...]:
        return self._sandbox.observed()


class RealWorldExecutor(ExecutorInterface):
    """Interface stub for a physical executor. Intentionally not implemented here."""
    provenance = Provenance.OBSERVED

    def __init__(self, executor_id: str = "real-world"):
        self.id = executor_id

    def run(self, experiment: Experiment, index: int) -> Outcome:
        raise NotImplementedError("no physical executor is implemented in this package; implement ExecutorInterface and obtain explicit approval")
