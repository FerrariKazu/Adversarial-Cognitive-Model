"""Eight-dimensional square-root unscented Kalman filter.

This module implements the active continuous-state filter in
``05_PROBABILISTIC_INFERENCE/UKF_AND_CONTINUOUS_STATE.md`` (v1.1).  The
committed sigma-point parameters are ``n=8, alpha=0.9, beta=2, kappa=0``;
all covariance weights are non-negative at that point and the covariance
factor is maintained by QR factorisation only.

The filter never stores a dense covariance as its primary state.  Triangular
solves are used for the gain and innovation likelihood, and the posterior
square root is obtained from a QR factorisation rather than a Cholesky
downdate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from scipy import linalg

from rhan_atlas.errors import ConfigError, NumericalError, ValidationError

STATE_DIM = 8
POSITION_DIM = 4
VELOCITY_DIM = 4
DIAGONAL_FLOOR = 1e-12
CONDITION_MAX = 1e12
PROCESS_JITTER = 1e-12
DEFAULT_HALF_LIFE_S = 2.0
DEFAULT_MEASUREMENT_FLOOR = 1e-6
DEFAULT_MEASUREMENT_CAP = 1e6


def _as_float_array(value: Any, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a numeric array") from exc
    if shape is not None and array.shape != shape:
        raise ValidationError(f"{name} must have shape {shape}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValidationError(f"{name} must be finite")
    return np.array(array, dtype=np.float64, copy=True, order="C")


def _check_lower_factor(sqrt_cov: np.ndarray, name: str = "sqrt_cov") -> None:
    if sqrt_cov.shape != (STATE_DIM, STATE_DIM):
        raise ValidationError(f"{name} must have shape {(STATE_DIM, STATE_DIM)}")
    if not np.allclose(sqrt_cov, np.tril(sqrt_cov), rtol=0.0, atol=1e-12):
        raise NumericalError("ukf", f"{name} must be lower triangular")
    diagonal = np.diag(sqrt_cov)
    if np.any(diagonal < DIAGONAL_FLOOR):
        raise NumericalError(
            "ukf", f"{name} diagonal below the numerical floor {DIAGONAL_FLOOR}"
        )
    covariance = sqrt_cov @ sqrt_cov.T
    if not np.all(np.isfinite(covariance)):
        raise NumericalError("ukf", f"{name} produces a non-finite covariance")
    condition = float(np.linalg.cond(covariance))
    if not math.isfinite(condition) or condition > CONDITION_MAX:
        raise NumericalError(
            "ukf", f"{name} covariance condition {condition:.3e} exceeds {CONDITION_MAX:.0e}"
        )


@dataclass(frozen=True)
class UKFParameters:
    """Committed scaled-UKF parameters for the 8-D state."""

    n: int = STATE_DIM
    alpha: float = 0.9
    beta: float = 2.0
    kappa: float = 0.0

    def __post_init__(self) -> None:
        if self.n != STATE_DIM:
            raise ValidationError(f"UKF state dimension must be {STATE_DIM}")
        for name in ("alpha", "beta", "kappa"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ConfigError("CONFIG_UKF_WEIGHT", f"{name} must be finite")
        if self.alpha <= 0.0:
            raise ConfigError("CONFIG_UKF_WEIGHT", "alpha must be positive")
        if self.kappa < 0.0:
            raise ConfigError("CONFIG_UKF_WEIGHT", "kappa must be non-negative")
        lam = self.lam
        if not math.isfinite(lam) or abs(self.n + lam) < 1e-12:
            raise ConfigError("CONFIG_UKF_WEIGHT", "n + lambda must be non-zero")
        if self.wc0 < 0.0:
            raise ConfigError(
                "CONFIG_UKF_WEIGHT",
                f"central covariance weight {self.wc0} is negative at the committed parameters",
            )
        if self.wmi < 0.0:
            raise ConfigError("CONFIG_UKF_WEIGHT", "non-central covariance weight is negative")

    @property
    def lam(self) -> float:
        return self.alpha * self.alpha * (self.n + self.kappa) - self.n

    @property
    def n_plus_lam(self) -> float:
        return self.n + self.lam

    @property
    def c(self) -> float:
        return math.sqrt(self.n_plus_lam)

    @property
    def wm0(self) -> float:
        return self.lam / self.n_plus_lam

    @property
    def wc0(self) -> float:
        return self.wm0 + (1.0 - self.alpha * self.alpha + self.beta)

    @property
    def wmi(self) -> float:
        return 1.0 / (2.0 * self.n_plus_lam)

    @property
    def mean_weights(self) -> np.ndarray:
        weights = np.full(2 * self.n + 1, self.wmi, dtype=np.float64)
        weights[0] = self.wm0
        return weights

    @property
    def covariance_weights(self) -> np.ndarray:
        weights = np.full(2 * self.n + 1, self.wmi, dtype=np.float64)
        weights[0] = self.wc0
        return weights

    @classmethod
    def from_config(cls, config: Any | None = None) -> "UKFParameters":
        if config is None:
            return cls()
        return cls(
            n=STATE_DIM,
            alpha=float(getattr(config, "ukf_alpha", 0.9)),
            beta=float(getattr(config, "ukf_beta", 2.0)),
            kappa=float(getattr(config, "ukf_kappa", 0.0)),
        )


DEFAULT_PARAMETERS = UKFParameters()


def qr_lower(matrix: np.ndarray, rows: int | None = None) -> np.ndarray:
    """Return lower-triangular ``S`` with ``S S^T = matrix matrix^T``.

    ``matrix`` has shape ``(n, L)``.  The QR factorisation is performed on
    ``matrix^T``; the diagonal signs of ``R`` are made non-negative so the
    returned factor is deterministic up to the input's column order.  ``rows``
    defaults to the 8-D state dimension; the 4-D measurement factor passes 4.
    """

    array = np.asarray(matrix, dtype=np.float64)
    if array.ndim != 2:
        raise ValidationError("qr_lower input must be two-dimensional")
    n, length = array.shape
    expected = STATE_DIM if rows is None else int(rows)
    if n != expected:
        raise ValidationError(f"qr_lower input must have {expected} rows")
    if not np.all(np.isfinite(array)):
        raise NumericalError("ukf", "qr_lower input contains non-finite values")
    if length == 0:
        return np.zeros((expected, expected), dtype=np.float64)
    if length < n:
        array = np.hstack([array, np.zeros((n, n - length), dtype=np.float64)])
    _, upper = np.linalg.qr(array.T, mode="reduced")
    signs = np.sign(np.diag(upper))
    signs[signs == 0.0] = 1.0
    upper = upper * signs[:, None]
    factor = np.tril(upper.T)
    if np.any(np.diag(factor) < 0.0):
        # Sign correction above should make this unreachable; fail closed.
        raise NumericalError("ukf", "QR factor has a negative diagonal after sign correction")
    return factor


@dataclass(frozen=True)
class UKFState:
    """Gaussian state stored as a mean and a lower-triangular square root."""

    mean: np.ndarray
    sqrt_cov: np.ndarray

    def __post_init__(self) -> None:
        mean = _as_float_array(self.mean, "mean", (STATE_DIM,))
        sqrt_cov = _as_float_array(self.sqrt_cov, "sqrt_cov", (STATE_DIM, STATE_DIM))
        _check_lower_factor(sqrt_cov)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "sqrt_cov", sqrt_cov)

    @property
    def covariance(self) -> np.ndarray:
        return self.sqrt_cov @ self.sqrt_cov.T

    @classmethod
    def from_covariance(cls, mean: Sequence[float], covariance: np.ndarray) -> "UKFState":
        mean_array = _as_float_array(mean, "mean", (STATE_DIM,))
        cov = _as_float_array(covariance, "covariance", (STATE_DIM, STATE_DIM))
        if not np.allclose(cov, cov.T, rtol=0.0, atol=1e-10):
            raise NumericalError("ukf", "covariance must be symmetric")
        eigenvalues = np.linalg.eigvalsh(cov)
        if float(eigenvalues[0]) < -1e-10:
            raise NumericalError("ukf", "covariance must be positive semidefinite")
        try:
            factor = linalg.cholesky(cov, lower=True)
        except linalg.LinAlgError as exc:
            raise NumericalError("ukf", "covariance is not positive definite") from exc
        return cls(mean=mean_array, sqrt_cov=factor)

    def with_covariance(self, covariance: np.ndarray) -> "UKFState":
        return type(self).from_covariance(self.mean, covariance)

    def copy(self) -> "UKFState":
        return type(self)(mean=self.mean.copy(), sqrt_cov=self.sqrt_cov.copy())


@dataclass(frozen=True)
class UKFUpdate:
    state: UKFState
    innovation: np.ndarray
    innovation_sqrt: np.ndarray
    predicted_measurement: np.ndarray
    gain: np.ndarray
    log_likelihood: float
    measurement_noise_clipped: bool


def sigma_points(state: UKFState, parameters: UKFParameters | None = None):
    """Return ``(X, Wm, Wc)`` for the committed scaled UKF."""

    params = parameters or DEFAULT_PARAMETERS
    mean = state.mean
    factor = state.sqrt_cov
    points = np.empty((2 * params.n + 1, params.n), dtype=np.float64)
    points[0] = mean
    scale = params.c
    for index in range(params.n):
        column = factor[:, index]
        points[1 + index] = mean + scale * column
        points[1 + params.n + index] = mean - scale * column
    return points, params.mean_weights, params.covariance_weights


def damping(dt: float, half_life_s: float = DEFAULT_HALF_LIFE_S) -> tuple[float, float]:
    """Return ``(d, g)`` for the damped constant-velocity transition.

    ``d`` is the retained velocity fraction and ``g`` the integrated
    displacement per unit initial velocity.  ``half_life_s=inf`` is the
    undamped (ordinary constant-velocity) limit.
    """

    if not math.isfinite(dt) or dt < 0.0:
        raise ValidationError("dt must be finite and non-negative")
    if math.isnan(half_life_s) or half_life_s <= 0.0:
        raise ValidationError("half_life_s must be positive or infinity")
    if math.isinf(half_life_s):
        return 1.0, dt
    decay = math.log(2.0) / half_life_s
    d = math.exp(-decay * dt)
    g = (1.0 - d) / decay
    return d, g


def transition_matrix(dt: float, half_life_s: float = DEFAULT_HALF_LIFE_S) -> np.ndarray:
    d, g = damping(dt, half_life_s)
    matrix = np.eye(STATE_DIM, dtype=np.float64)
    matrix[:POSITION_DIM, POSITION_DIM:] = g * np.eye(POSITION_DIM)
    matrix[POSITION_DIM:, POSITION_DIM:] = d * np.eye(VELOCITY_DIM)
    return matrix


def process_noise_sqrt(
    dt: float,
    q_pos: float,
    q_vel: float,
    half_life_s: float = DEFAULT_HALF_LIFE_S,
) -> np.ndarray:
    """Lower square root of ``Q(dt)`` with the committed block structure."""

    if not math.isfinite(q_pos) or q_pos < 0.0:
        raise ValidationError("q_pos must be finite and non-negative")
    if not math.isfinite(q_vel) or q_vel < 0.0:
        raise ValidationError("q_vel must be finite and non-negative")
    d, _ = damping(dt, half_life_s)
    variances = np.concatenate(
        [
            np.full(POSITION_DIM, q_pos * dt, dtype=np.float64),
            np.full(VELOCITY_DIM, q_vel * (1.0 - d * d), dtype=np.float64),
        ]
    )
    covariance = np.diag(variances) + PROCESS_JITTER * np.eye(STATE_DIM)
    try:
        return linalg.cholesky(covariance, lower=True)
    except linalg.LinAlgError:
        # The added jitter normally makes this unreachable; keep the fallback
        # explicit and logged by the caller rather than fabricating a factor.
        raise NumericalError("ukf", "process-noise covariance is not positive definite")


def predict(
    state: UKFState,
    dt: float,
    *,
    q_pos: float,
    q_vel: float,
    half_life_s: float = DEFAULT_HALF_LIFE_S,
    parameters: UKFParameters | None = None,
    transition: Callable[[np.ndarray, float], np.ndarray] | None = None,
) -> UKFState:
    """UKF prediction step using QR factorisation for the covariance."""

    params = parameters or DEFAULT_PARAMETERS
    points, mean_weights, covariance_weights = sigma_points(state, params)
    if transition is None:
        matrix = transition_matrix(dt, half_life_s)
        propagated = points @ matrix.T
    else:
        try:
            propagated = np.asarray(
                [transition(point, dt) for point in points], dtype=np.float64
            )
        except Exception as exc:  # pragma: no cover - defensive boundary
            raise NumericalError("ukf", "transition function failed") from exc
        if propagated.shape != (2 * params.n + 1, STATE_DIM):
            raise NumericalError("ukf", "transition must return one 8-D point per sigma point")
    mean = mean_weights @ propagated
    deviations = np.sqrt(covariance_weights)[:, None] * (propagated - mean)
    process_sqrt = process_noise_sqrt(dt, q_pos, q_vel, half_life_s)
    factor = qr_lower(np.hstack([deviations.T, process_sqrt]))
    return UKFState(mean=mean, sqrt_cov=factor)


def _measurement_noise(
    measurement_logvar: Sequence[float] | float,
    floor: float,
    cap: float,
) -> tuple[np.ndarray, bool]:
    if isinstance(measurement_logvar, (int, float)) and not isinstance(measurement_logvar, bool):
        logvars = np.full(POSITION_DIM, float(measurement_logvar), dtype=np.float64)
    else:
        logvars = np.asarray(measurement_logvar, dtype=np.float64)
        if logvars.shape != (POSITION_DIM,):
            raise ValidationError(f"measurement_logvar must have shape {(POSITION_DIM,)}")
    if not np.all(np.isfinite(logvars)):
        raise ValidationError("measurement_logvar must be finite")
    variances = np.exp(logvars)
    clipped = bool(np.any(variances < floor) or np.any(variances > cap))
    variances = np.clip(variances, floor, cap)
    return variances, clipped


def update(
    state: UKFState,
    measurement: Sequence[float],
    measurement_logvar: Sequence[float] | float,
    *,
    parameters: UKFParameters | None = None,
    measurement_noise_floor: float = DEFAULT_MEASUREMENT_FLOOR,
    measurement_noise_cap: float = DEFAULT_MEASUREMENT_CAP,
) -> UKFUpdate:
    """UKF measurement update with triangular-solve gain and QR posterior."""

    params = parameters or DEFAULT_PARAMETERS
    z = _as_float_array(measurement, "measurement", (POSITION_DIM,))
    variances, clipped = _measurement_noise(
        measurement_logvar, measurement_noise_floor, measurement_noise_cap
    )
    measurement_sqrt = np.diag(np.sqrt(variances))

    points, mean_weights, covariance_weights = sigma_points(state, params)
    predicted_measurement = mean_weights @ points[:, :POSITION_DIM]
    measurement_deviation = np.sqrt(covariance_weights)[:, None] * (
        points[:, :POSITION_DIM] - predicted_measurement
    )
    innovation_sqrt = qr_lower(
        np.hstack([measurement_deviation.T, measurement_sqrt]), rows=POSITION_DIM
    )
    innovation_covariance = innovation_sqrt @ innovation_sqrt.T
    condition = float(np.linalg.cond(innovation_covariance))
    if not math.isfinite(condition) or condition > CONDITION_MAX:
        raise NumericalError(
            "ukf",
            f"innovation covariance condition {condition:.3e} exceeds {CONDITION_MAX:.0e}",
        )

    state_deviation = np.sqrt(covariance_weights)[:, None] * (points - state.mean)
    cross_covariance = state_deviation.T @ measurement_deviation

    # K = P_xz P_z^{-1} = A S_z^{-1}, where A = P_xz S_z^{-T}.
    # Solve S_z A^T = P_xz^T, then S_z^T K^T = A^T; never invert P_z.
    intermediate = linalg.solve_triangular(
        innovation_sqrt, cross_covariance.T, lower=True, check_finite=True
    )
    gain_transposed = linalg.solve_triangular(
        innovation_sqrt.T, intermediate, lower=False, check_finite=True
    )
    gain = gain_transposed.T

    innovation = z - predicted_measurement
    mean = state.mean + gain @ innovation

    # P = (I-KH)P^-(I-KH)^T + K R K^T, realised as a QR factor.
    residual = state_deviation - measurement_deviation @ gain.T
    posterior_columns = np.hstack([residual.T, gain @ measurement_sqrt])
    posterior_sqrt = qr_lower(posterior_columns)
    posterior = UKFState(mean=mean, sqrt_cov=posterior_sqrt)

    solved = linalg.solve_triangular(
        innovation_sqrt, innovation, lower=True, check_finite=True
    )
    log_determinant = float(np.sum(np.log(np.diag(innovation_sqrt))))
    log_likelihood = (
        -0.5 * float(solved @ solved)
        - log_determinant
        - 0.5 * POSITION_DIM * math.log(2.0 * math.pi)
    )
    return UKFUpdate(
        state=posterior,
        innovation=innovation,
        innovation_sqrt=innovation_sqrt,
        predicted_measurement=predicted_measurement,
        gain=gain,
        log_likelihood=log_likelihood,
        measurement_noise_clipped=clipped,
    )


__all__ = [
    "CONDITION_MAX",
    "DEFAULT_HALF_LIFE_S",
    "DEFAULT_MEASUREMENT_CAP",
    "DEFAULT_MEASUREMENT_FLOOR",
    "DEFAULT_PARAMETERS",
    "DIAGONAL_FLOOR",
    "POSITION_DIM",
    "STATE_DIM",
    "UKFParameters",
    "UKFState",
    "UKFUpdate",
    "damping",
    "predict",
    "process_noise_sqrt",
    "qr_lower",
    "sigma_points",
    "transition_matrix",
    "update",
]
