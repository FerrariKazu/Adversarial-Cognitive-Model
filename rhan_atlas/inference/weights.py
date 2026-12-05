"""Importance-weight construction and one-batch normalization.

The active equation is exactly ``IMPORTANCE_WEIGHTING.md`` section 2 under the
frozen posterior assignment contract (ADR-017, Option A):

    log w_t = log w_{t-1} + log Z
              + sum_g log phi_g(E_g | x_scope(g), M_g, R_t)

where ``Z = sum_a p(a|T) p(z|a)`` over the enumerated assignments.  The
assignment prior, detector, geometry/clutter, existence (Gamma), continuous,
and categorical terms all cancel between target and proposal:

- ``q_a(a) = p(a|T) p(z|a) / Z``  (posterior proposal)  ->  pi_a / q_a = Z
- ``q_x = p(x | ...)`` and ``q_c = p(c | ...)``  (bootstrap)  -> cancel
- ``q_Gamma = p(Gamma | Gamma_prev)``  -> cancel

There is **no** ``+log K_actual`` (or ``log N_max``) correction and **no**
standalone ``+log p(Gamma_t | Gamma_{t-1})`` term in this profile.  The
``k_actual`` field of ``WeightTerms`` is ``1``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

from rhan_atlas.errors import NumericalError, ValidationError

ESS_DEPLETION_TOLERANCE = 1e-9
WEIGHT_SUM_TOLERANCE = 1e-12
STORE_FLOOR = 1e-300


def logsumexp(values: Iterable[float]) -> float:
    vals = [float(value) for value in values]
    if not vals:
        return -math.inf
    finite = [value for value in vals if value != -math.inf]
    if not finite:
        return -math.inf
    if any(math.isnan(value) or value == math.inf for value in vals):
        raise NumericalError("weights", "log weight must be finite or -inf")
    maximum = max(finite)
    return maximum + math.log(math.fsum(math.exp(value - maximum) for value in finite))


@dataclass(frozen=True)
class MeasurementChannelTerms:
    """Per-detection detector, geometry, and clutter channels.

    Every detection contributes exactly one detector term and exactly one of
    geometry or clutter.  A detection assigned to an entity or birth uses the
    geometry channel; a clutter detection uses the clutter channel.  Reusing
    a box/mask likelihood as a factor or detector term is rejected by the
    shape and channel rules rather than silently double-counted.
    """

    detector_log_by_detection: tuple[float, ...]
    geometry_log_by_detection: tuple[float | None, ...]
    clutter_log_by_detection: tuple[float | None, ...]

    def __post_init__(self) -> None:
        detectors = tuple(float(value) for value in self.detector_log_by_detection)
        geometry = tuple(self.geometry_log_by_detection)
        clutter = tuple(self.clutter_log_by_detection)
        if not (len(detectors) == len(geometry) == len(clutter)):
            raise ValidationError("measurement channel vectors must have equal length")
        for detector in detectors:
            if math.isnan(detector) or detector == math.inf:
                raise ValidationError("detector channel must be finite or -inf")
        for index, (geom, clut) in enumerate(zip(geometry, clutter)):
            if (geom is None) == (clut is None):
                raise ValidationError(
                    f"detection {index} must contribute exactly one of geometry or clutter"
                )
            for value in (geom, clut):
                if value is not None and (math.isnan(float(value)) or float(value) == math.inf):
                    raise ValidationError("geometry/clutter channel must be finite or -inf")
        object.__setattr__(self, "detector_log_by_detection", detectors)
        object.__setattr__(self, "geometry_log_by_detection", geometry)
        object.__setattr__(self, "clutter_log_by_detection", clutter)

    @property
    def log_total(self) -> float:
        total = math.fsum(self.detector_log_by_detection)
        for value in self.geometry_log_by_detection:
            if value is not None:
                total += float(value)
        for value in self.clutter_log_by_detection:
            if value is not None:
                total += float(value)
        return total

    @property
    def n_detections(self) -> int:
        return len(self.detector_log_by_detection)


@dataclass(frozen=True)
class FactorTerms:
    """One applied factor per factor id, in canonical order."""

    factor_ids: tuple[str, ...]
    log_likelihoods: tuple[float, ...]

    def __post_init__(self) -> None:
        ids = tuple(str(value) for value in self.factor_ids)
        likelihoods = tuple(float(value) for value in self.log_likelihoods)
        if len(ids) != len(likelihoods):
            raise ValidationError("factor ids and likelihoods must have equal length")
        if len(set(ids)) != len(ids):
            raise ValidationError("a factor may be applied only once per belief version")
        for likelihood in likelihoods:
            if math.isnan(likelihood) or likelihood == math.inf:
                raise ValidationError("factor likelihood must be finite or -inf")
        object.__setattr__(self, "factor_ids", ids)
        object.__setattr__(self, "log_likelihoods", likelihoods)

    @property
    def log_total(self) -> float:
        return math.fsum(self.log_likelihoods)


@dataclass(frozen=True)
class WeightTerms:
    assignment_log_prior: float
    measurement: MeasurementChannelTerms
    factors: FactorTerms = FactorTerms((), ())
    existence_log_prior: float = 0.0
    categorical_log_transition: float = 0.0
    k_actual: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.k_actual, int) or isinstance(self.k_actual, bool) or self.k_actual < 1:
            raise ValidationError("k_actual must be a positive integer")
        for name in ("assignment_log_prior", "existence_log_prior", "categorical_log_transition"):
            value = float(getattr(self, name))
            if math.isnan(value) or value == math.inf:
                raise ValidationError(f"{name} must be finite or -inf")
            object.__setattr__(self, name, value)

    @property
    def log_increment(self) -> float:
        return math.fsum(
            [
                self.assignment_log_prior,
                self.measurement.log_total,
                self.factors.log_total,
                self.existence_log_prior,
                self.categorical_log_transition,
                math.log(self.k_actual),
            ]
        )

    def components(self) -> dict[str, float]:
        return {
            "assignment_log_prior": self.assignment_log_prior,
            "detector_log": math.fsum(self.measurement.detector_log_by_detection),
            "geometry_log": math.fsum(
                float(value) for value in self.measurement.geometry_log_by_detection if value is not None
            ),
            "clutter_log": math.fsum(
                float(value) for value in self.measurement.clutter_log_by_detection if value is not None
            ),
            "factor_log": self.factors.log_total,
            "existence_log_prior": self.existence_log_prior,
            "categorical_log_transition": self.categorical_log_transition,
            "proposal_log_q_a": math.log(self.k_actual),
            "total": self.log_increment,
        }

    def assert_accounting(self, recorded_components: Mapping[str, float] | None = None) -> None:
        """Check that the recorded increments sum to the total exactly."""

        components = self.components()
        if recorded_components is not None:
            for key, value in recorded_components.items():
                if key == "total":
                    continue
                if key not in components:
                    raise ValidationError(f"unknown weight component {key!r}")
                if not math.isclose(float(value), components[key], rel_tol=0.0, abs_tol=1e-12):
                    raise ValidationError(f"weight component {key!r} does not match its terms")
        recorded_total = math.fsum(
            components[key] for key in components if key != "total"
        )
        if not math.isclose(recorded_total, self.log_increment, rel_tol=0.0, abs_tol=1e-12):
            raise ValidationError("weight components do not sum to the log increment")


@dataclass(frozen=True)
class NormalizationResult:
    weights: tuple[float, ...]
    log_weights: tuple[float, ...]
    log_partition: float
    ess: float
    status: str
    floored_count: int

    @property
    def depleted(self) -> bool:
        return self.status == "PARTICLE_DEPLETION"


def normalize_log_weights(log_weights: Sequence[float]) -> NormalizationResult:
    values = tuple(float(value) for value in log_weights)
    count = len(values)
    if count == 0:
        raise ValidationError("at least one log weight is required")
    if any(math.isnan(value) or value == math.inf for value in values):
        raise NumericalError("weights", "log weight must be finite or -inf")

    log_partition = logsumexp(values)
    if log_partition == -math.inf:
        return NormalizationResult(
            weights=tuple(0.0 for _ in values),
            log_weights=tuple(-math.inf for _ in values),
            log_partition=-math.inf,
            ess=0.0,
            status="PARTICLE_DEPLETION",
            floored_count=count,
        )

    weights = [0.0 if value == -math.inf else math.exp(value - log_partition) for value in values]
    total = math.fsum(weights)
    if total <= 0.0 or not math.isfinite(total):
        raise NumericalError("weights", "normalization produced a non-positive mass")
    weights = [weight / total for weight in weights]
    if not math.isclose(math.fsum(weights), 1.0, rel_tol=0.0, abs_tol=WEIGHT_SUM_TOLERANCE):
        raise NumericalError("weights", "normalized weights do not sum to 1")

    squared = math.fsum(weight * weight for weight in weights)
    if squared <= 0.0:
        raise NumericalError("weights", "ESS denominator is zero")
    ess = 1.0 / squared
    if ess < 1.0 - 1e-9 or ess > count + 1e-9:
        raise NumericalError("weights", f"ESS {ess} is outside [1, {count}]")
    ess = min(float(count), max(1.0, ess))
    floored = sum(1 for weight in weights if 0.0 < weight < STORE_FLOOR)
    status = "PARTICLE_DEPLETION" if ess <= 1.0 + ESS_DEPLETION_TOLERANCE else "OK"
    return NormalizationResult(
        weights=tuple(weights),
        log_weights=tuple(math.log(weight) if weight > 0.0 else -math.inf for weight in weights),
        log_partition=log_partition,
        ess=ess,
        status=status,
        floored_count=floored,
    )


def effective_sample_size(weights: Sequence[float]) -> float:
    if not weights:
        raise ValidationError("at least one weight is required")
    total = math.fsum(float(weight) for weight in weights)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValidationError("weights must sum to 1")
    squared = math.fsum(float(weight) ** 2 for weight in weights)
    if squared <= 0.0:
        raise NumericalError("weights", "ESS denominator is zero")
    return min(float(len(weights)), max(1.0, 1.0 / squared))


__all__ = [
    "ESS_DEPLETION_TOLERANCE",
    "FactorTerms",
    "MeasurementChannelTerms",
    "NormalizationResult",
    "STORE_FLOOR",
    "WEIGHT_SUM_TOLERANCE",
    "WeightTerms",
    "effective_sample_size",
    "logsumexp",
    "normalize_log_weights",
]
