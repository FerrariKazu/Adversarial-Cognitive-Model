"""Typed inputs, records, and status objects for the Wave 2 belief filter."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

import numpy as np

from rhan_atlas.errors import ValidationError
from rhan_atlas.inference.ukf import UKFParameters, UKFState


def _array(value, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape:
        raise ValidationError(f"{name} must have shape {shape}")
    if not np.all(np.isfinite(array)):
        raise ValidationError(f"{name} must be finite")
    return np.array(array, copy=True)


@dataclass(frozen=True)
class InitialEntity:
    entity_id: str
    mean: np.ndarray
    sqrt_cov: np.ndarray

    def __post_init__(self) -> None:
        if not self.entity_id:
            raise ValidationError("initial entity_id must be non-empty")
        object.__setattr__(self, "mean", _array(self.mean, (8,), "initial mean"))
        object.__setattr__(
            self, "sqrt_cov", _array(self.sqrt_cov, (8, 8), "initial sqrt_cov")
        )
        # Constructing the UKF state performs the triangular/condition checks.
        UKFState(mean=self.mean, sqrt_cov=self.sqrt_cov)

    @property
    def state(self) -> UKFState:
        return UKFState(mean=self.mean, sqrt_cov=self.sqrt_cov)


@dataclass(frozen=True)
class DetectionMeasurement:
    detection_id: str
    geometry: np.ndarray
    geometry_logvar: np.ndarray | float
    detector_log_mark: float = 0.0
    clutter_detector_log_mark: float = 0.0
    association_log_masses: tuple[float, ...] = ()
    birth_log_mass: float = 0.0
    clutter_log_mass: float = 0.0
    birth_prior_mean: np.ndarray | None = None
    birth_prior_sqrt_cov: np.ndarray | None = None
    clutter_log_density: float | None = None

    def __post_init__(self) -> None:
        if not self.detection_id:
            raise ValidationError("detection_id must be non-empty")
        object.__setattr__(self, "geometry", _array(self.geometry, (4,), "geometry"))
        if isinstance(self.geometry_logvar, (int, float)) and not isinstance(
            self.geometry_logvar, bool
        ):
            logvar = float(self.geometry_logvar)
            if not math.isfinite(logvar):
                raise ValidationError("geometry_logvar must be finite")
            object.__setattr__(self, "geometry_logvar", logvar)
        else:
            object.__setattr__(
                self,
                "geometry_logvar",
                _array(self.geometry_logvar, (4,), "geometry_logvar"),
            )
        for name in (
            "detector_log_mark",
            "clutter_detector_log_mark",
            "birth_log_mass",
            "clutter_log_mass",
        ):
            value = float(getattr(self, name))
            if math.isnan(value) or value == math.inf:
                raise ValidationError(f"{name} must be finite or -inf")
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "association_log_masses",
            tuple(float(value) for value in self.association_log_masses),
        )
        if any(math.isnan(value) or value == math.inf for value in self.association_log_masses):
            raise ValidationError("association_log_masses must be finite or -inf")
        if self.birth_prior_mean is not None:
            object.__setattr__(
                self, "birth_prior_mean", _array(self.birth_prior_mean, (8,), "birth_prior_mean")
            )
        if self.birth_prior_sqrt_cov is not None:
            object.__setattr__(
                self,
                "birth_prior_sqrt_cov",
                _array(self.birth_prior_sqrt_cov, (8, 8), "birth_prior_sqrt_cov"),
            )
            if self.birth_prior_mean is None:
                raise ValidationError("birth prior sqrt_cov requires birth_prior_mean")
            UKFState(mean=self.birth_prior_mean, sqrt_cov=self.birth_prior_sqrt_cov)
        if self.clutter_log_density is not None:
            value = float(self.clutter_log_density)
            if not math.isfinite(value):
                raise ValidationError("clutter_log_density must be finite")
            object.__setattr__(self, "clutter_log_density", value)


@dataclass(frozen=True)
class FactorGroup:
    """A proposition-scoped categorical factor on one entity."""

    factor_id: str
    entity_id: str
    log_likelihoods: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.factor_id or not self.entity_id:
            raise ValidationError("factor_id and entity_id must be non-empty")
        likelihoods = tuple(float(value) for value in self.log_likelihoods)
        if not likelihoods:
            raise ValidationError("factor likelihood vector must be non-empty")
        if any(math.isnan(value) or value == math.inf for value in likelihoods):
            raise ValidationError("factor likelihoods must be finite or -inf")
        object.__setattr__(self, "log_likelihoods", likelihoods)


@dataclass(frozen=True)
class EpochObservation:
    epoch: int
    timestamp_ns: int
    detections: tuple[DetectionMeasurement, ...]
    factors: tuple[FactorGroup, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.epoch, int) or isinstance(self.epoch, bool) or self.epoch < 0:
            raise ValidationError("epoch must be a non-negative integer")
        if not isinstance(self.timestamp_ns, int) or isinstance(self.timestamp_ns, bool):
            raise ValidationError("timestamp_ns must be an integer")
        detections = tuple(self.detections)
        ids = [detection.detection_id for detection in detections]
        if len(ids) != len(set(ids)):
            raise ValidationError("detection ids must be unique within an epoch")
        factors = tuple(self.factors)
        factor_ids = [factor.factor_id for factor in factors]
        if len(factor_ids) != len(set(factor_ids)):
            raise ValidationError("factor ids must be unique within an epoch")
        object.__setattr__(self, "detections", detections)
        object.__setattr__(self, "factors", factors)


@dataclass(frozen=True)
class FilterModel:
    q_pos: float = 1.0
    q_vel: float = 0.1
    half_life_s: float = 2.0
    birth_prior_mean: np.ndarray = field(default_factory=lambda: np.zeros(8))
    birth_prior_sqrt_cov: np.ndarray = field(default_factory=lambda: np.eye(8) * 0.5)
    survival_probability: float = 1.0
    birth_existence_log_probability: float = 0.0
    miss_log_probability: float = 0.0
    clutter_log_density: float = 0.0
    default_association_log_mass: float = 0.0
    categorical_size: int = 2
    measurement_noise_floor: float = 1e-6
    measurement_noise_cap: float = 1e6
    ukf_parameters: UKFParameters = field(default_factory=UKFParameters)

    def __post_init__(self) -> None:
        for name in ("q_pos", "q_vel", "birth_existence_log_probability", "miss_log_probability", "clutter_log_density"):
            value = float(getattr(self, name))
            if math.isnan(value) or value == math.inf:
                raise ValidationError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        if self.q_pos < 0.0 or self.q_vel < 0.0:
            raise ValidationError("q_pos and q_vel must be non-negative")
        if not (0.0 <= self.survival_probability <= 1.0):
            raise ValidationError("survival_probability must be in [0, 1]")
        if self.half_life_s <= 0.0 or math.isnan(self.half_life_s):
            raise ValidationError("half_life_s must be positive")
        if self.categorical_size < 1:
            raise ValidationError("categorical_size must be positive")
        object.__setattr__(
            self, "birth_prior_mean", _array(self.birth_prior_mean, (8,), "birth_prior_mean")
        )
        object.__setattr__(
            self,
            "birth_prior_sqrt_cov",
            _array(self.birth_prior_sqrt_cov, (8, 8), "birth_prior_sqrt_cov"),
        )
        UKFState(mean=self.birth_prior_mean, sqrt_cov=self.birth_prior_sqrt_cov)

    @property
    def birth_state(self) -> UKFState:
        return UKFState(mean=self.birth_prior_mean, sqrt_cov=self.birth_prior_sqrt_cov)

    @property
    def categorical_prior(self) -> tuple[float, ...]:
        value = 1.0 / self.categorical_size
        return tuple(value for _ in range(self.categorical_size))


@dataclass(frozen=True)
class LagEpochRecord:
    epoch: int
    entity_ids: tuple[str, ...]
    detection_ids: tuple[str, ...]
    detections: tuple[DetectionMeasurement, ...]
    predicted_states: Mapping[str, UKFState]
    choice_log_masses: tuple[tuple[float, ...], ...]
    log_partition_choices: float
    base_existence_log: float
    detector_association_log: tuple[float, ...]
    detector_birth_log: tuple[float, ...]
    detector_clutter_log: tuple[float, ...]
    miss_log_probability: float
    clutter_log_density: float
    timestamp_ns: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "predicted_states", MappingProxyType(dict(self.predicted_states))
        )
        object.__setattr__(
            self,
            "choice_log_masses",
            tuple(tuple(float(value) for value in row) for row in self.choice_log_masses),
        )


@dataclass(frozen=True)
class SmoothedMarginal:
    epoch: int
    weights_by_particle_id: Mapping[int, float]
    unique_ancestors: int
    status: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "weights_by_particle_id",
            MappingProxyType(dict(self.weights_by_particle_id)),
        )


@dataclass(frozen=True)
class InferenceStatus:
    state: str = "COMPLETE"
    reason: str | None = None
    assignment_tail_bound: float | None = None
    ess: float = 0.0
    n_particles: int = 0
    resampled: bool = False
    mh_performed: bool = False
    rejuvenation_acceptance: tuple[float, float] | None = None
    unique_discrete_histories: int = 0
    diversity_status: str = "OK"
    budget: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.state not in {"COMPLETE", "INCOMPLETE", "FAILED"}:
            raise ValidationError("invalid inference state")
        object.__setattr__(self, "budget", MappingProxyType(dict(self.budget)))


@dataclass(frozen=True)
class FilterSnapshot:
    version: int
    epoch: int
    particles: tuple
    status: InferenceStatus
    checkpoint_id: str | None
    smoothed: tuple[SmoothedMarginal, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


__all__ = [
    "DetectionMeasurement",
    "EpochObservation",
    "FactorGroup",
    "FilterModel",
    "FilterSnapshot",
    "InferenceStatus",
    "InitialEntity",
    "LagEpochRecord",
    "SmoothedMarginal",
]
