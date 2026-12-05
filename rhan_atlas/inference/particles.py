"""Particle record for the fixed-lag Rao-Blackwellized filter.

The particle structure follows ``PARTICLE_MODEL.md``: one normalized weight,
per-entity existence, discrete epoch history, per-entity continuous UKF state,
per-entity categorical distribution, open-group summary, ancestry, and a stable
particle id.  The record is immutable at the API boundary.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Iterable, Mapping

from rhan_atlas.errors import ValidationError
from rhan_atlas.inference.ukf import UKFState


@dataclass(frozen=True)
class EpochDiscrete:
    epoch: int
    assignment_id: str
    born: tuple[str, ...] = ()
    died: tuple[str, ...] = ()
    missed: tuple[str, ...] = ()
    clutter: tuple[str, ...] = ()
    assignment_tail_bound: float | None = None
    assignment_sampled_uniformly: bool = True
    entity_ids: tuple[str, ...] = ()
    detection_ids: tuple[str, ...] = ()
    destinations: tuple[tuple[str, str | None], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.epoch, int) or isinstance(self.epoch, bool) or self.epoch < 0:
            raise ValidationError("epoch must be a non-negative integer")
        if not self.assignment_id:
            raise ValidationError("assignment_id must be non-empty")
        for name in ("born", "died", "missed", "clutter", "entity_ids", "detection_ids"):
            object.__setattr__(self, name, tuple(str(value) for value in getattr(self, name)))
        object.__setattr__(
            self,
            "destinations",
            tuple(tuple(value) for value in self.destinations),
        )
        if self.assignment_tail_bound is not None:
            bound = float(self.assignment_tail_bound)
            if not math.isfinite(bound) or bound < 0.0 or bound > 1.0:
                raise ValidationError("assignment_tail_bound must be in [0, 1] or None")
            object.__setattr__(self, "assignment_tail_bound", bound)
        for destination in self.destinations:
            if not isinstance(destination, tuple) or len(destination) not in (1, 2):
                raise ValidationError("destination must be (kind,) or (kind, entity_id)")
            if destination[0] not in {"E", "B", "C"}:
                raise ValidationError("destination kind must be E, B, or C")
        if self.detection_ids and self.destinations and len(self.detection_ids) != len(self.destinations):
            raise ValidationError("detection_ids and destinations must have equal length")


def _freeze_mapping(values: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType({str(key): value for key, value in values.items()})


@dataclass(frozen=True)
class Particle:
    particle_id: int
    weight: float
    existence: Mapping[str, bool]
    discrete_history: tuple[EpochDiscrete, ...]
    continuous: Mapping[str, UKFState]
    categorical: Mapping[str, tuple[float, ...]]
    ancestry: tuple[int, ...]
    open_groups: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.particle_id, int) or isinstance(self.particle_id, bool):
            raise ValidationError("particle_id must be an integer")
        if self.particle_id < 0:
            raise ValidationError("particle_id must be non-negative")
        weight = float(self.weight)
        if not math.isfinite(weight) or weight < 0.0:
            raise ValidationError("particle weight must be finite and non-negative")
        object.__setattr__(self, "weight", weight)

        existence = {str(key): bool(value) for key, value in self.existence.items()}
        continuous = dict(self.continuous)
        categorical = {str(key): tuple(float(x) for x in value) for key, value in self.categorical.items()}
        for entity_id, present in existence.items():
            if present and entity_id not in continuous:
                raise ValidationError(f"active entity {entity_id!r} has no continuous state")
            if present and entity_id not in categorical:
                raise ValidationError(f"active entity {entity_id!r} has no categorical state")
        for entity_id, state in continuous.items():
            if not isinstance(state, UKFState):
                raise ValidationError(f"continuous state for {entity_id!r} must be UKFState")
        for entity_id, distribution in categorical.items():
            if not distribution:
                raise ValidationError(f"categorical distribution for {entity_id!r} is empty")
            if any(not math.isfinite(value) or value < 0.0 for value in distribution):
                raise ValidationError(f"categorical distribution for {entity_id!r} must be non-negative")
            total = math.fsum(distribution)
            if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
                raise ValidationError(f"categorical distribution for {entity_id!r} must sum to 1")
        object.__setattr__(self, "existence", MappingProxyType(existence))
        object.__setattr__(self, "continuous", MappingProxyType(continuous))
        object.__setattr__(self, "categorical", MappingProxyType(categorical))
        object.__setattr__(self, "discrete_history", tuple(self.discrete_history))
        object.__setattr__(self, "ancestry", tuple(int(value) for value in self.ancestry))
        object.__setattr__(
            self,
            "open_groups",
            tuple(tuple(str(value) for value in group) for group in self.open_groups),
        )

    @property
    def log_weight(self) -> float:
        return -math.inf if self.weight == 0.0 else math.log(self.weight)

    @property
    def active_entity_ids(self) -> tuple[str, ...]:
        return tuple(sorted(entity for entity, present in self.existence.items() if present))

    def with_weight(self, weight: float) -> "Particle":
        return replace(self, weight=weight)

    def copy(self) -> "Particle":
        return replace(
            self,
            existence=dict(self.existence),
            continuous={key: value.copy() for key, value in self.continuous.items()},
            categorical=dict(self.categorical),
            discrete_history=tuple(self.discrete_history),
            ancestry=tuple(self.ancestry),
            open_groups=tuple(self.open_groups),
        )


def uniform_weights(count: int) -> tuple[float, ...]:
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValidationError("particle count must be a positive integer")
    weight = 1.0 / count
    return tuple(weight for _ in range(count))


def validate_particle_set(particles: Iterable[Particle], *, expected_count: int | None = None) -> tuple[Particle, ...]:
    result = tuple(particles)
    if not result:
        raise ValidationError("particle set must not be empty")
    if expected_count is not None and len(result) != expected_count:
        raise ValidationError(f"particle set must contain {expected_count} particles")
    ids = [particle.particle_id for particle in result]
    if len(set(ids)) != len(ids):
        raise ValidationError("particle ids must be unique")
    total = math.fsum(particle.weight for particle in result)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValidationError("particle weights must sum to 1")
    return result


__all__ = [
    "EpochDiscrete",
    "Particle",
    "uniform_weights",
    "validate_particle_set",
]
