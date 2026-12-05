"""Typed runtime configuration and hard resource limits.

The canonical default values live in
``RHAN-ATLAS/11_SOFTWARE_ENGINEERING/runtime_defaults.json``.  This module loads
that file when present and otherwise uses the same documented defaults.  Invalid
values fail closed with a ``CONFIG_*`` code; they are never clamped.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping

from rhan_atlas.contracts.base import find_schema_dir
from rhan_atlas.errors import ConfigError
from rhan_atlas.serialization.canonical import sha256_canonical

CONFIG_SCHEMA_VERSION = "1.1"
S_PARTICLE = 8192
S_ASSIGNMENT = 512
HARD_BOUNDS = {
    "particles_parent": (1, 4096),
    "particles_candidate": (1, 4096),
    "particles_retained": (1, 4096),
    "assignment_cap": (1, 1024),
    "search_node_cap": (1, 1_000_000),
    "mh_sweeps": (0, 16),
    "lag_epochs": (1, 120),
    "max_working_memory_mb": (64, 512),
    "max_persistent_particles": (1, 12288),
}
UKF_ALPHA_BOUNDS = (0.5176, 1.932)


@dataclass(frozen=True)
class ResourceLimits:
    max_persistent_particles: int
    max_working_memory_mb: int
    max_entities: int
    assignment_cap: int
    search_node_cap: int
    assignment_work_cap: int
    search_work_cap: int
    tail_tolerance: float


@dataclass(frozen=True)
class RuntimeConfig:
    schema_version: str = CONFIG_SCHEMA_VERSION
    seed: int = 0
    particles_parent: int = 512
    particles_candidate: int = 512
    particles_retained: int = 512
    max_persistent_particles: int = 1536
    max_working_memory_mb: int = 256
    lag_epochs: int = 30
    lag_seconds: float = 2.0
    max_entities: int = 8
    assignment_cap: int = 256
    search_node_cap: int = 4096
    assignment_work_cap: int = 131072
    use_p3_sys: bool = False
    search_work_cap: int = 2097152
    tail_tolerance: float = 1e-4
    ess_fraction: float = 0.5
    force_resample: bool = False
    mh_sweeps: int = 2
    mh_mix: tuple[float, float] = (0.7, 0.3)
    computation_budget: int = 3
    sensing_budget: int = 2
    decision_threshold: float = 0.5
    conflict_threshold: float = 0.5
    velocity_damping_half_life_s: float = 2.0
    ukf_alpha: float = 0.9
    ukf_beta: float = 2.0
    ukf_kappa: float = 0.0
    measurement_noise_floor: float = 1e-6
    measurement_noise_cap: float = 1e6
    covariance_condition_max: float = 1e12
    device: str = "cpu"

    def __post_init__(self) -> None:
        self._validate()

    @property
    def limits(self) -> ResourceLimits:
        return ResourceLimits(
            max_persistent_particles=self.max_persistent_particles,
            max_working_memory_mb=self.max_working_memory_mb,
            max_entities=self.max_entities,
            assignment_cap=self.assignment_cap,
            search_node_cap=self.search_node_cap,
            assignment_work_cap=self.assignment_work_cap,
            search_work_cap=self.search_work_cap,
            tail_tolerance=self.tail_tolerance,
        )

    def _validate(self) -> None:
        for name, (minimum, maximum) in HARD_BOUNDS.items():
            value = getattr(self, name)
            _require_int(name, value)
            if value < minimum or value > maximum:
                raise ConfigError("CONFIG_BOUND", f"{name}={value} outside [{minimum}, {maximum}]")
        if self.schema_version != CONFIG_SCHEMA_VERSION:
            raise ConfigError(
                "CONFIG_SCHEMA", f"schema_version must be {CONFIG_SCHEMA_VERSION!r}"
            )
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ConfigError("CONFIG_BOUND", "seed must be a non-negative integer")
        if not (0.0 < self.tail_tolerance <= 0.5):
            raise ConfigError("CONFIG_BOUND", "tail_tolerance must be in (0, 0.5]")
        if not (0.0 < self.ess_fraction <= 1.0):
            raise ConfigError("CONFIG_BOUND", "ess_fraction must be in (0, 1]")
        if not isinstance(self.force_resample, bool):
            raise ConfigError("CONFIG_BOUND", "force_resample must be a boolean")
        if not isinstance(self.use_p3_sys, bool):
            raise ConfigError("CONFIG_BOUND", "use_p3_sys must be a boolean")
        if not (UKF_ALPHA_BOUNDS[0] <= self.ukf_alpha <= UKF_ALPHA_BOUNDS[1]):
            raise ConfigError(
                "CONFIG_UKF_WEIGHT",
                f"ukf_alpha={self.ukf_alpha} outside [{UKF_ALPHA_BOUNDS[0]}, {UKF_ALPHA_BOUNDS[1]}]",
            )
        if self.ukf_beta <= 0.0:
            raise ConfigError("CONFIG_BOUND", "ukf_beta must be positive")
        if self.ukf_kappa < 0.0:
            raise ConfigError("CONFIG_BOUND", "ukf_kappa must be non-negative")
        if self.measurement_noise_floor <= 0.0:
            raise ConfigError("CONFIG_BOUND", "measurement_noise_floor must be positive")
        if self.measurement_noise_cap < self.measurement_noise_floor:
            raise ConfigError("CONFIG_BOUND", "measurement_noise_cap must not be below the floor")
        if self.covariance_condition_max <= 0.0:
            raise ConfigError("CONFIG_BOUND", "covariance_condition_max must be positive")
        if self.device not in {"cpu", "cuda"}:
            raise ConfigError("CONFIG_BOUND", "device must be 'cpu' or 'cuda'")
        if len(self.mh_mix) != 2:
            raise ConfigError("CONFIG_BOUND", "mh_mix must contain exactly two entries")
        if any(not math.isfinite(value) or value < 0.0 for value in self.mh_mix):
            raise ConfigError("CONFIG_BOUND", "mh_mix entries must be finite and non-negative")
        if not (1 <= self.max_entities <= 4096):
            raise ConfigError("CONFIG_BOUND", "max_entities outside [1, 4096]")
        if self.lag_seconds < 0.0:
            raise ConfigError("CONFIG_BOUND", "lag_seconds must be non-negative")
        for name, value in (
            ("computation_budget", self.computation_budget),
            ("sensing_budget", self.sensing_budget),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ConfigError("CONFIG_BOUND", f"{name} must be a non-negative integer")
        for name, value in (
            ("decision_threshold", self.decision_threshold),
            ("conflict_threshold", self.conflict_threshold),
        ):
            if not math.isfinite(value) or not (0.0 <= value <= 1.0):
                raise ConfigError("CONFIG_BOUND", f"{name} must be in [0, 1]")

        invariants = {
            "particles_candidate": self.particles_parent,
            "particles_retained": self.particles_parent,
            "max_persistent_particles": self.particles_retained + 2 * self.particles_retained,
            "assignment_work_cap": self.particles_parent * self.assignment_cap,
            "search_work_cap": self.particles_parent * self.search_node_cap,
        }
        for name, expected in invariants.items():
            actual = getattr(self, name)
            if actual != expected:
                raise ConfigError(
                    "CONFIG_INVARIANT", f"{name}={actual} must equal {expected}"
                )
        working_bytes = (
            self.particles_parent * (S_PARTICLE + self.assignment_cap * S_ASSIGNMENT)
            + self.particles_candidate * S_PARTICLE
            + self.lag_epochs * self.particles_retained * S_PARTICLE
        )
        if working_bytes > self.max_working_memory_mb * 1024 * 1024:
            raise ConfigError(
                "CONFIG_BOUND",
                f"estimated working memory {working_bytes} exceeds {self.max_working_memory_mb} MiB",
            )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for field in fields(self):
            value = getattr(self, field.name)
            result[field.name] = list(value) if field.name == "mh_mix" else value
        return result

    def config_hash(self) -> str:
        return sha256_canonical(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, strict: bool = True) -> "RuntimeConfig":
        if not isinstance(data, Mapping):
            raise ConfigError("CONFIG_TYPE", "configuration must be a mapping")
        known = {field.name for field in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown and strict:
            raise ConfigError("CONFIG_UNKNOWN", f"unknown keys: {', '.join(unknown)}")
        kwargs = {key: value for key, value in data.items() if key in known}
        if "mh_mix" in kwargs:
            if not isinstance(kwargs["mh_mix"], (list, tuple)) or len(kwargs["mh_mix"]) != 2:
                raise ConfigError("CONFIG_BOUND", "mh_mix must contain exactly two entries")
            kwargs["mh_mix"] = tuple(float(value) for value in kwargs["mh_mix"])
        return cls(**kwargs)

    @classmethod
    def from_json_file(cls, path: str | Path, *, strict: bool = True) -> "RuntimeConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data, strict=strict)


def _require_int(name: str, value: Any) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ConfigError("CONFIG_TYPE", f"{name} must be an integer")


def default_config_path() -> Path | None:
    try:
        schema_dir = find_schema_dir()
    except Exception:
        return None
    candidate = schema_dir.parent / "11_SOFTWARE_ENGINEERING" / "runtime_defaults.json"
    return candidate if candidate.exists() else None


def load_defaults(*, strict: bool = True) -> RuntimeConfig:
    path = default_config_path()
    if path is None:
        return RuntimeConfig()
    return RuntimeConfig.from_json_file(path, strict=strict)


def validate_config(config: RuntimeConfig) -> RuntimeConfig:
    if not isinstance(config, RuntimeConfig):
        raise ConfigError("CONFIG_TYPE", "validate_config requires RuntimeConfig")
    config._validate()
    return config


__all__ = [
    "CONFIG_SCHEMA_VERSION",
    "HARD_BOUNDS",
    "ResourceLimits",
    "RuntimeConfig",
    "default_config_path",
    "load_defaults",
    "validate_config",
]
