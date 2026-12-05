"""Independent dense-matrix Kalman reference for G3 and G4 evidence.

This module is deliberately not a wrapper around the production square-root
UKF.  It re-derives the linear-Gaussian predict/update equations with dense
covariances and ``numpy.linalg`` only, so a UKF result can be compared against
a separately implemented reference rather than against itself.

It is a verification tool, not a production inference path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

STATE_DIM = 8
POSITION_DIM = 4


@dataclass(frozen=True)
class GaussianState:
    mean: np.ndarray
    covariance: np.ndarray

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=np.float64)
        covariance = np.asarray(self.covariance, dtype=np.float64)
        if mean.shape != (STATE_DIM,):
            raise ValueError(f"mean must have shape {(STATE_DIM,)}")
        if covariance.shape != (STATE_DIM, STATE_DIM):
            raise ValueError(f"covariance must have shape {(STATE_DIM, STATE_DIM)}")
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(covariance)):
            raise ValueError("Gaussian state must be finite")
        object.__setattr__(self, "mean", mean.copy())
        object.__setattr__(self, "covariance", covariance.copy())


def transition_matrix(dt: float, half_life_s: float = 2.0) -> np.ndarray:
    """Dense damped constant-velocity transition, derived independently."""

    if not math.isfinite(dt) or dt < 0.0:
        raise ValueError("dt must be finite and non-negative")
    if not (half_life_s > 0.0):
        raise ValueError("half_life_s must be positive")
    if math.isinf(half_life_s):
        retention, displacement = 1.0, dt
    else:
        rate = math.log(2.0) / half_life_s
        retention = math.exp(-rate * dt)
        displacement = (1.0 - retention) / rate
    matrix = np.eye(STATE_DIM)
    matrix[0:4, 4:8] = displacement * np.eye(4)
    matrix[4:8, 4:8] = retention * np.eye(4)
    return matrix


def process_covariance(
    dt: float, q_pos: float, q_vel: float, half_life_s: float = 2.0
) -> np.ndarray:
    matrix = transition_matrix(dt, half_life_s)
    retention = matrix[4, 4]
    variances = np.concatenate(
        [
            np.full(4, q_pos * dt, dtype=np.float64),
            np.full(4, q_vel * (1.0 - retention * retention), dtype=np.float64),
        ]
    )
    return np.diag(variances)


def predict(
    state: GaussianState,
    dt: float,
    *,
    q_pos: float,
    q_vel: float,
    half_life_s: float = 2.0,
) -> GaussianState:
    matrix = transition_matrix(dt, half_life_s)
    mean = matrix @ state.mean
    covariance = matrix @ state.covariance @ matrix.T + process_covariance(
        dt, q_pos, q_vel, half_life_s
    )
    covariance = 0.5 * (covariance + covariance.T)
    return GaussianState(mean=mean, covariance=covariance)


@dataclass(frozen=True)
class KalmanUpdate:
    state: GaussianState
    innovation: np.ndarray
    innovation_covariance: np.ndarray
    log_likelihood: float


def update(
    state: GaussianState,
    measurement: Sequence[float],
    measurement_covariance: np.ndarray,
) -> KalmanUpdate:
    z = np.asarray(measurement, dtype=np.float64)
    if z.shape != (POSITION_DIM,):
        raise ValueError(f"measurement must have shape {(POSITION_DIM,)}")
    noise = np.asarray(measurement_covariance, dtype=np.float64)
    if noise.shape != (POSITION_DIM, POSITION_DIM):
        raise ValueError(f"measurement covariance must have shape {(POSITION_DIM, POSITION_DIM)}")
    innovation = z - state.mean[:POSITION_DIM]
    innovation_covariance = state.covariance[:POSITION_DIM, :POSITION_DIM] + noise
    innovation_covariance = 0.5 * (innovation_covariance + innovation_covariance.T)
    solved = np.linalg.solve(innovation_covariance, innovation)
    gain = state.covariance[:, :POSITION_DIM] @ np.linalg.inv(innovation_covariance)
    mean = state.mean + gain @ innovation
    covariance = state.covariance - gain @ state.covariance[:POSITION_DIM, :]
    covariance = 0.5 * (covariance + covariance.T)
    sign, log_determinant = np.linalg.slogdet(innovation_covariance)
    if sign <= 0.0:
        raise np.linalg.LinAlgError("innovation covariance is not positive definite")
    log_likelihood = (
        -0.5 * float(innovation @ solved)
        - 0.5 * float(log_determinant)
        - 0.5 * POSITION_DIM * math.log(2.0 * math.pi)
    )
    return KalmanUpdate(
        state=GaussianState(mean=mean, covariance=covariance),
        innovation=innovation,
        innovation_covariance=innovation_covariance,
        log_likelihood=log_likelihood,
    )


def nees(state: GaussianState, truth: Sequence[float]) -> float:
    truth_array = np.asarray(truth, dtype=np.float64)
    if truth_array.shape != (STATE_DIM,):
        raise ValueError(f"truth must have shape {(STATE_DIM,)}")
    error = truth_array - state.mean
    solved = np.linalg.solve(state.covariance, error)
    return float(error @ solved)


__all__ = [
    "GaussianState",
    "KalmanUpdate",
    "nees",
    "predict",
    "process_covariance",
    "transition_matrix",
    "update",
]
