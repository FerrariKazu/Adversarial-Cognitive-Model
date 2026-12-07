"""Finite discrete structural causal models (SCMs) with exact interventional semantics.

Scope (deliberately narrow): every variable is discrete, every mechanism is an explicit conditional probability table, and the model
is small enough to enumerate (2^k assignments).  Latent variables are allowed and summed out.  ``dist(do)`` is the exact distribution of
the OBSERVED variables under the mutilated graph (variables in ``do`` are set, their own mechanism removed).  Nothing here discovers
structure: a hypothesis is a fully specified SCM supplied by the user.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..core.errors import ConfigError
from ..core.hashing import sha256_obj

Assignment = Tuple[int, ...]


@dataclass(frozen=True)
class Var:
    name: str
    parents: Tuple[str, ...]
    cpt: Mapping[Tuple[int, ...], Tuple[float, ...]]      # parent values -> P(var = 0..card-1)
    latent: bool = False
    card: int = 2


def root(name: str, p1: float = 0.5, latent: bool = False) -> Var:
    return Var(name, (), {(): (1.0 - p1, p1)}, latent)


def noisy_copy(name: str, parent: str, eps: float, latent: bool = False) -> Var:
    """Binary child that copies its parent with probability 1 - eps."""
    return Var(name, (parent,), {(0,): (1.0 - eps, eps), (1,): (eps, 1.0 - eps)}, latent)


def table(name: str, parents: Sequence[str], fn, latent: bool = False) -> Var:
    """Binary variable with P(var=1 | parent values) = fn(*parent_values)."""
    cpt = {}
    for pv in itertools.product((0, 1), repeat=len(parents)):
        p1 = float(fn(*pv))
        cpt[pv] = (1.0 - p1, p1)
    return Var(name, tuple(parents), cpt, latent)


class SCM:
    def __init__(self, hid: str, variables: Sequence[Var], description: str = ""):
        self.hid, self.description = hid, description
        self.vars: Tuple[Var, ...] = tuple(variables)
        names = [v.name for v in self.vars]
        if len(set(names)) != len(names):
            raise ConfigError(f"{hid}: duplicate variable names")
        seen = set()
        for v in self.vars:
            for p in v.parents:
                if p not in seen:
                    raise ConfigError(f"{hid}: parent {p!r} of {v.name!r} must be listed before it (topological order, acyclic)")
            for pv in itertools.product(*[range(next(u for u in self.vars if u.name == p).card) for p in v.parents]):
                row = v.cpt.get(pv)
                if row is None or len(row) != v.card or min(row) < 0 or abs(sum(row) - 1.0) > 1e-9:
                    raise ConfigError(f"{hid}: bad CPT row {pv} for {v.name!r}")
            seen.add(v.name)
        self.names = tuple(names)
        # CANONICAL cell order: observed variables sorted by NAME, so every SCM over the same observed variables indexes outcomes identically
        # (otherwise a hypothesis whose topological order differs, e.g. Y->X, would be compared to counts in the wrong cell order).
        self.observed = tuple(sorted(v.name for v in self.vars if not v.latent))
        self._cache: Dict[Tuple, np.ndarray] = {}
        self._obs_idx = [self.names.index(n) for n in self.observed]

    # ------------------------------------------------------------------ exact distributions
    def outcome_space(self) -> List[Assignment]:
        cards = [next(v for v in self.vars if v.name == n).card for n in self.observed]
        return list(itertools.product(*[range(c) for c in cards]))

    def dist(self, do: Optional[Mapping[str, int]] = None) -> np.ndarray:
        """P(observed assignment | do(do)) over ``outcome_space()`` (exact, by enumeration)."""
        do = dict(do or {})
        for k, val in do.items():
            if k not in self.observed:
                raise ConfigError(f"{self.hid}: cannot intervene on {k!r} (latent or unknown)")
            if not 0 <= val < next(v for v in self.vars if v.name == k).card:
                raise ConfigError(f"{self.hid}: do({k}={val}) out of range")
        key = tuple(sorted(do.items()))
        if key in self._cache:
            return self._cache[key]
        space = self.outcome_space()
        index = {a: i for i, a in enumerate(space)}
        out = np.zeros(len(space))
        for full in itertools.product(*[range(v.card) for v in self.vars]):
            val = dict(zip(self.names, full))
            p = 1.0
            for v in self.vars:
                if v.name in do:
                    p *= 1.0 if val[v.name] == do[v.name] else 0.0
                else:
                    p *= v.cpt[tuple(val[q] for q in v.parents)][val[v.name]]
                if p == 0.0:
                    break
            if p:
                out[index[tuple(full[i] for i in self._obs_idx)]] += p
        out.setflags(write=False)
        self._cache[key] = out
        return out

    def sample_counts(self, do: Optional[Mapping[str, int]], n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.multinomial(n, self.dist(do))

    # ------------------------------------------------------------------ identity
    def canonical(self) -> Dict:
        return {"hid": self.hid, "vars": [{"name": v.name, "parents": list(v.parents), "latent": v.latent, "card": v.card,
                                           "cpt": [[list(k), [round(float(x), 12) for x in row]] for k, row in sorted(v.cpt.items())]}
                                          for v in self.vars]}

    def digest(self) -> str:
        return sha256_obj(self.canonical())[:16]

    @staticmethod
    def from_canonical(d: Dict, description: str = "") -> "SCM":
        vs = [Var(v["name"], tuple(v["parents"]), {tuple(k): tuple(row) for k, row in v["cpt"]}, v["latent"], v["card"]) for v in d["vars"]]
        return SCM(d["hid"], vs, description)
