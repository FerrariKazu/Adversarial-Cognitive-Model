"""W4-Action: contract for action-conditioned prediction, simulator interface and identifiability audit.

W4-Passive learns how an object's representation changes with a *given* camera pose in a recorded sequence; it says nothing about
what an agent's action would cause.  W4-Action conditions on an action and therefore needs data where the action is
(approximately) independent of the state given the past — otherwise the action effect is not identified.  ``audit_action_dataset``
checks the minimum conditions and returns an explicit ``identifiable`` verdict plus reasons; training scripts refuse to start
W4-Action when it is False unless forced.

Real action-labelled data: none is bundled or selected (BLOCKERS B-006). SIMULATED data from ``rhan.simulator`` may be used for
architecture tests and controlled studies only; models trained on it carry provenance SIMULATED.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np

from ..core.provenance import Provenance


@dataclass(frozen=True)
class ActionSpec:
    names: Tuple[str, ...]
    low: Tuple[float, ...]
    high: Tuple[float, ...]
    additive: bool = True            # net action over several steps = sum of step actions (required by make_windows)

    @property
    def dim(self) -> int:
        return len(self.names)


@dataclass
class SimObservation:
    frame_id: int
    feature: np.ndarray
    pose: np.ndarray
    visibility: float
    quality: float
    cost: float
    provenance: Provenance = Provenance.SIMULATED


class SimulatorInterface(ABC):
    """Controlled-camera / controlled-world interface (W4-Action data, W5 controlled mode, W7 testbeds)."""

    action_spec: ActionSpec

    @abstractmethod
    def reset(self, seed: int) -> SimObservation: ...

    @abstractmethod
    def step(self, action: np.ndarray) -> SimObservation: ...

    @abstractmethod
    def truth(self) -> Dict[str, Any]:
        """Hidden ground truth for the EVALUATOR only. Policies must never receive this."""


@dataclass
class ActionAuditReport:
    identifiable: bool
    reasons: List[str]
    action_std: np.ndarray
    state_predictability_r2: float          # held-out R2 of the best of {linear, nonlinear} predictor of the action from the state
    coverage: float
    n_transitions: int
    linear_r2: float = 0.0
    nonlinear_cv_r2: float = 0.0


def _basis(Z: np.ndarray, n_rff: int, seed: int) -> np.ndarray:
    """Standardised state -> [state, squares, random Fourier features]: a fixed, cheap nonlinear basis."""
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 1.0, (Z.shape[1], n_rff))
    b = rng.uniform(0, 2 * np.pi, n_rff)
    return np.concatenate([Z, Z ** 2, np.sqrt(2.0 / n_rff) * np.cos(Z @ W + b)], 1)


def _cv_r2(B: np.ndarray, y: np.ndarray, folds: int = 5, l2: float = 1.0) -> float:
    """K-fold held-out R2 of ridge(y ~ B) (pooled over output dims) — held out so a flexible basis cannot 'predict' by memorising."""
    n = len(y)
    idx = np.random.default_rng(0).permutation(n)
    sse = 0.0
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        mu = B[tr].mean(0)
        Btr = np.concatenate([B[tr] - mu, np.ones((len(tr), 1))], 1)
        A = Btr.T @ Btr + l2 * np.eye(Btr.shape[1])
        beta = np.linalg.solve(A, Btr.T @ y[tr])
        pred = np.concatenate([B[te] - mu, np.ones((len(te), 1))], 1) @ beta
        sse += ((y[te] - pred) ** 2).sum()
    return float(1 - sse / max(((y - y.mean(0)) ** 2).sum(), 1e-12))


def audit_action_dataset(actions: np.ndarray, prev_state: np.ndarray, spec: ActionSpec, r2_max: float = 0.5, min_std: float = 1e-3,
                         min_coverage: float = 0.3, bins: int = 5, n_rff: int = 64) -> ActionAuditReport:
    """actions[t] must be the action executed AFTER ``prev_state[t]`` (alignment is the caller's responsibility and is tested).

    Flags: (1) a constant action dimension, (2) actions that are predictable from the previous state — linearly OR through a fixed
    nonlinear basis, always scored on held-out folds — so the action effect cannot be separated from the state's own dynamics,
    (3) actions concentrated in a small part of the action space.  A pass means "none of these necessary conditions failed"; it is
    NOT a proof of identifiability (unobserved confounders cannot be seen from logged data)."""
    a, s = np.asarray(actions, float), np.asarray(prev_state, float)
    reasons: List[str] = []
    sd = a.std(0)
    if (sd < min_std).any():
        reasons.append(f"constant action dimension(s): {[spec.names[i] for i in np.where(sd < min_std)[0]]}")
    Z = (s - s.mean(0)) / (s.std(0) + 1e-9)
    y = a - a.mean(0)
    r2_lin = _cv_r2(Z, y)
    r2_nl = _cv_r2(_basis(Z, n_rff, seed=0), y)
    r2 = max(r2_lin, r2_nl)
    if r2 > r2_max:
        kind = "linearly" if r2_lin >= r2_nl else "nonlinearly"
        reasons.append(f"actions are {kind} predictable from the previous state (held-out R2={r2:.2f} > {r2_max}): "
                       "the effect of the action is confounded with the state")
    lo, hi = np.array(spec.low), np.array(spec.high)
    idx = np.clip(((a - lo) / np.maximum(hi - lo, 1e-9) * bins).astype(int), 0, bins - 1)
    cov = len({tuple(r) for r in idx}) / float(bins ** spec.dim)
    if cov < min_coverage:
        reasons.append(f"actions cover only {cov:.0%} of the action grid (< {min_coverage:.0%})")
    return ActionAuditReport(not reasons, reasons, sd, r2, cov, len(a), r2_lin, r2_nl)
