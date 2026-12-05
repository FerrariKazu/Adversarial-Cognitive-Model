"""Forward-filtering checkpoint store and deterministic resume state.

A boundary checkpoint is a resumable, forward-filtering state at the epoch
where the lag window begins.  It is not a smoothed history and it does not
contain retained lag state.

The additional ``export_state``/``import_state`` helpers on the filter store
the complete deterministic continuation state: particles, history, epoch
metadata, and every RNG bit-generator state.  Importing that state and then
stepping produces the same subsequent particles and assignments as an
uninterrupted run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from rhan_atlas.errors import IntegrityError, ValidationError
from rhan_atlas.inference.particles import EpochDiscrete, Particle
from rhan_atlas.inference.ukf import UKFState

SAMPLER_VERSIONS = {
    "assignment": "posterior-v1",
    "resampling": "systematic-v1",
    "mh": "mh-v1",
    "ukf": "ukf-v1",
}


def _epoch_to_payload(edge: EpochDiscrete) -> dict[str, Any]:
    return {
        "epoch": edge.epoch,
        "assignment_id": edge.assignment_id,
        "born": list(edge.born),
        "died": list(edge.died),
        "missed": list(edge.missed),
        "clutter": list(edge.clutter),
        "assignment_tail_bound": edge.assignment_tail_bound,
        "assignment_sampled_uniformly": edge.assignment_sampled_uniformly,
        "entity_ids": list(edge.entity_ids),
        "detection_ids": list(edge.detection_ids),
        "destinations": [list(destination) for destination in edge.destinations],
    }


def _epoch_from_payload(payload: Mapping[str, Any]) -> EpochDiscrete:
    return EpochDiscrete(
        epoch=int(payload["epoch"]),
        assignment_id=str(payload["assignment_id"]),
        born=tuple(payload.get("born", ())),
        died=tuple(payload.get("died", ())),
        missed=tuple(payload.get("missed", ())),
        clutter=tuple(payload.get("clutter", ())),
        assignment_tail_bound=payload.get("assignment_tail_bound"),
        assignment_sampled_uniformly=bool(payload.get("assignment_sampled_uniformly", True)),
        entity_ids=tuple(payload.get("entity_ids", ())),
        detection_ids=tuple(payload.get("detection_ids", ())),
        destinations=tuple(tuple(destination) for destination in payload.get("destinations", ())),
    )


def particle_to_payload(particle: Particle) -> dict[str, Any]:
    return {
        "particle_id": int(particle.particle_id),
        "weight": float(particle.weight),
        "existence": dict(particle.existence),
        "discrete_history": [_epoch_to_payload(edge) for edge in particle.discrete_history],
        "continuous": {
            entity_id: {
                "mean": state.mean.tolist(),
                "sqrt_cov": state.sqrt_cov.tolist(),
            }
            for entity_id, state in particle.continuous.items()
        },
        "categorical": {
            entity_id: list(distribution)
            for entity_id, distribution in particle.categorical.items()
        },
        "ancestry": list(particle.ancestry),
        "open_groups": [list(group) for group in particle.open_groups],
    }


def particle_from_payload(payload: Mapping[str, Any]) -> Particle:
    continuous = {
        entity_id: UKFState(
            mean=np.asarray(values["mean"], dtype=np.float64),
            sqrt_cov=np.asarray(values["sqrt_cov"], dtype=np.float64),
        )
        for entity_id, values in payload.get("continuous", {}).items()
    }
    categorical = {
        entity_id: tuple(float(value) for value in values)
        for entity_id, values in payload.get("categorical", {}).items()
    }
    return Particle(
        particle_id=int(payload["particle_id"]),
        weight=float(payload["weight"]),
        existence=dict(payload.get("existence", {})),
        discrete_history=tuple(
            _epoch_from_payload(edge) for edge in payload.get("discrete_history", ())
        ),
        continuous=continuous,
        categorical=categorical,
        ancestry=tuple(int(value) for value in payload.get("ancestry", ())),
        open_groups=tuple(tuple(group) for group in payload.get("open_groups", ())),
    )


def particles_to_payload(particles: Sequence[Particle]) -> list[dict[str, Any]]:
    return [particle_to_payload(particle) for particle in particles]


def particles_from_payload(payload: Sequence[Mapping[str, Any]]) -> tuple[Particle, ...]:
    return tuple(particle_from_payload(item) for item in payload)


@dataclass(frozen=True)
class Checkpoint:
    checkpoint_id: str
    epoch: int
    timestamp_ns: int
    particle_count: int
    particle_ids: tuple[int, ...]
    weights: tuple[float, ...]
    ancestry: tuple[tuple[int, ...], ...]
    existence: tuple[dict[str, bool], ...]
    continuous: tuple[dict[str, np.ndarray], ...]
    categorical: tuple[dict[str, tuple[float, ...]], ...]
    discrete_history: tuple[tuple, ...]
    metadata: Mapping[str, object] = field(default_factory=dict)
    rng_states: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    version: int = 0
    filter_epoch: int | None = None
    last_timestamp_ns: int | None = None
    sampler_versions: Mapping[str, str] = field(
        default_factory=lambda: dict(SAMPLER_VERSIONS)
    )
    resume_state: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if not self.checkpoint_id:
            raise ValidationError("checkpoint_id must be non-empty")
        if not isinstance(self.epoch, int) or isinstance(self.epoch, bool) or self.epoch < 0:
            raise ValidationError("checkpoint epoch must be a non-negative integer")
        if self.particle_count != len(self.weights):
            raise ValidationError("checkpoint particle_count must match weights")
        if len(self.particle_ids) != self.particle_count:
            raise ValidationError("checkpoint particle_ids must match particle_count")
        object.__setattr__(self, "metadata", dict(self.metadata))
        object.__setattr__(
            self,
            "rng_states",
            {str(name): dict(value) for name, value in self.rng_states.items()},
        )
        object.__setattr__(self, "sampler_versions", dict(self.sampler_versions))
        if self.resume_state is not None:
            object.__setattr__(self, "resume_state", dict(self.resume_state))
        if self.filter_epoch is not None:
            if not isinstance(self.filter_epoch, int) or self.filter_epoch < -1:
                raise ValidationError("filter_epoch must be an integer >= -1")


@dataclass
class CheckpointStore:
    directory: Path | None = None
    records: dict[str, Checkpoint] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)

    def write(self, checkpoint: Checkpoint) -> None:
        if checkpoint.checkpoint_id in self.records:
            raise IntegrityError("duplicate checkpoint_id")
        self.records[checkpoint.checkpoint_id] = checkpoint
        if self.directory is not None:
            path = self.directory / f"{checkpoint.checkpoint_id}.json"
            payload = {
                "checkpoint_id": checkpoint.checkpoint_id,
                "epoch": checkpoint.epoch,
                "timestamp_ns": checkpoint.timestamp_ns,
                "particle_count": checkpoint.particle_count,
                "particle_ids": list(checkpoint.particle_ids),
                "weights": list(checkpoint.weights),
                "ancestry": [list(row) for row in checkpoint.ancestry],
                "existence": [dict(row) for row in checkpoint.existence],
                "continuous": [
                    {key: value.tolist() for key, value in row.items()}
                    for row in checkpoint.continuous
                ],
                "categorical": [dict(row) for row in checkpoint.categorical],
                "discrete_history": [
                    [_epoch_to_payload(edge) for edge in row]
                    for row in checkpoint.discrete_history
                ],
                "metadata": checkpoint.metadata,
                "rng_states": checkpoint.rng_states,
                "version": checkpoint.version,
                "filter_epoch": checkpoint.filter_epoch,
                "last_timestamp_ns": checkpoint.last_timestamp_ns,
                "sampler_versions": checkpoint.sampler_versions,
                "resume_state": checkpoint.resume_state,
            }
            path.write_text(json.dumps(payload), encoding="utf-8")

    def get(self, checkpoint_id: str) -> Checkpoint:
        if checkpoint_id not in self.records:
            raise ValidationError(f"unknown checkpoint_id {checkpoint_id!r}")
        return self.records[checkpoint_id]

    def read(self, checkpoint_id: str) -> Checkpoint:
        if checkpoint_id in self.records:
            return self.records[checkpoint_id]
        if self.directory is None:
            raise ValidationError(f"unknown checkpoint_id {checkpoint_id!r}")
        path = self.directory / f"{checkpoint_id}.json"
        if not path.exists():
            raise ValidationError(f"unknown checkpoint_id {checkpoint_id!r}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        checkpoint = Checkpoint(
            checkpoint_id=str(payload["checkpoint_id"]),
            epoch=int(payload["epoch"]),
            timestamp_ns=int(payload["timestamp_ns"]),
            particle_count=int(payload["particle_count"]),
            particle_ids=tuple(int(value) for value in payload["particle_ids"]),
            weights=tuple(float(value) for value in payload["weights"]),
            ancestry=tuple(tuple(int(v) for v in row) for row in payload["ancestry"]),
            existence=tuple(dict(row) for row in payload["existence"]),
            continuous=tuple(
                {
                    entity_id: np.asarray(values, dtype=np.float64)
                    for entity_id, values in row.items()
                }
                for row in payload["continuous"]
            ),
            categorical=tuple(
                {
                    entity_id: tuple(float(v) for v in values)
                    for entity_id, values in row.items()
                }
                for row in payload["categorical"]
            ),
            discrete_history=tuple(
                tuple(_epoch_from_payload(edge) for edge in row)
                for row in payload["discrete_history"]
            ),
            metadata=dict(payload.get("metadata", {})),
            rng_states=dict(payload.get("rng_states", {})),
            version=int(payload.get("version", 0)),
            filter_epoch=payload.get("filter_epoch"),
            last_timestamp_ns=payload.get("last_timestamp_ns"),
            sampler_versions=dict(payload.get("sampler_versions", SAMPLER_VERSIONS)),
            resume_state=payload.get("resume_state"),
        )
        self.records[checkpoint_id] = checkpoint
        return checkpoint

    def restore_particles(self, checkpoint: Checkpoint) -> list[Particle]:
        particles: list[Particle] = []
        for index in range(checkpoint.particle_count):
            continuous: dict[str, UKFState] = {}
            for entity_id, values in checkpoint.continuous[index].items():
                array = np.asarray(values, dtype=np.float64)
                continuous[entity_id] = UKFState(
                    mean=array[:8],
                    sqrt_cov=array[8:].reshape(8, 8),
                )
            existence = checkpoint.existence[index]
            categorical = {
                key: tuple(float(value) for value in value_tuple)
                for key, value_tuple in checkpoint.categorical[index].items()
            }
            history = tuple(checkpoint.discrete_history[index])
            ancestry = tuple(int(value) for value in checkpoint.ancestry[index])
            particles.append(
                Particle(
                    particle_id=int(checkpoint.particle_ids[index]),
                    weight=float(checkpoint.weights[index]),
                    existence=existence,
                    discrete_history=history,
                    continuous=continuous,
                    categorical=categorical,
                    ancestry=ancestry,
                    open_groups=(),
                )
            )
        return particles


def make_checkpoint(
    *,
    checkpoint_id: str,
    epoch: int,
    timestamp_ns: int,
    particles: Sequence[Particle],
    rng_states: Mapping[str, Mapping[str, object]] | None = None,
    version: int = 0,
    filter_epoch: int | None = None,
    last_timestamp_ns: int | None = None,
    sampler_versions: Mapping[str, str] | None = None,
    resume_state: Mapping[str, object] | None = None,
) -> Checkpoint:
    if not particles:
        raise ValidationError("checkpoint requires at least one particle")
    return Checkpoint(
        checkpoint_id=checkpoint_id,
        epoch=epoch,
        timestamp_ns=timestamp_ns,
        particle_count=len(particles),
        particle_ids=tuple(particle.particle_id for particle in particles),
        weights=tuple(particle.weight for particle in particles),
        ancestry=tuple(particle.ancestry for particle in particles),
        existence=tuple(dict(particle.existence) for particle in particles),
        continuous=tuple(
            {
                entity_id: np.concatenate(
                    [state.mean, state.sqrt_cov.reshape(-1)]
                )
                for entity_id, state in particle.continuous.items()
            }
            for particle in particles
        ),
        categorical=tuple(dict(particle.categorical) for particle in particles),
        discrete_history=tuple(particle.discrete_history for particle in particles),
        metadata={},
        rng_states={} if rng_states is None else rng_states,
        version=version,
        filter_epoch=filter_epoch,
        last_timestamp_ns=last_timestamp_ns,
        sampler_versions=(
            dict(SAMPLER_VERSIONS) if sampler_versions is None else sampler_versions
        ),
        resume_state=resume_state,
    )


__all__ = [
    "Checkpoint",
    "CheckpointStore",
    "SAMPLER_VERSIONS",
    "make_checkpoint",
    "particle_from_payload",
    "particle_to_payload",
    "particles_from_payload",
    "particles_to_payload",
]
