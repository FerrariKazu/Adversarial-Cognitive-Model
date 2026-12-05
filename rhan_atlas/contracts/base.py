"""Schema-bound immutable record base classes.

The JSON Schema files in ``RHAN-ATLAS/12_SCHEMAS`` are the authoritative external
contracts.  These classes do not restate those schemas; every construction is
validated against the canonical schema and every serialization is canonical JSON.
"""

from __future__ import annotations

import dataclasses
import os
import types
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, ClassVar, Union, get_args, get_origin, get_type_hints

from rhan_atlas.errors import SchemaError
from rhan_atlas.serialization.canonical import canonical_json_bytes, jsonable

REQUIRED_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
REQUIRED_JSONSCHEMA_VERSION = "4.23.0"

SCHEMA_TITLES = {
    "ObservationRecord",
    "EvidenceFactor",
    "EvidenceGroup",
    "EntityState",
    "AssociationBelief",
    "BeliefSnapshot",
    "LagBoundaryCheckpoint",
    "ConflictRecord",
    "StatePrediction",
    "Decision",
    "AuditEntry",
}


def find_schema_dir() -> Path:
    """Locate the canonical schema directory without duplicating schema files."""

    env = os.environ.get("RHAN_ATLAS_SCHEMA_DIR")
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env))
    here = Path(__file__).resolve()
    candidates.extend(
        [
            here.parents[2] / "RHAN-ATLAS" / "12_SCHEMAS",
            Path.cwd() / "RHAN-ATLAS" / "12_SCHEMAS",
            Path.cwd() / "12_SCHEMAS",
        ]
    )
    for candidate in candidates:
        if (candidate / "observation_record.schema.json").exists():
            return candidate
    raise SchemaError(
        "canonical schema directory not found; set RHAN_ATLAS_SCHEMA_DIR to "
        "the RHAN-ATLAS/12_SCHEMAS directory"
    )


_SCHEMA_CACHE: dict[str, Any] | None = None


def schema_validators() -> dict[str, Any]:
    global _SCHEMA_CACHE
    if _SCHEMA_CACHE is not None:
        return _SCHEMA_CACHE
    try:
        import jsonschema
        from jsonschema import Draft202012Validator, FormatChecker
        from referencing import Registry, Resource
    except ImportError as exc:  # pragma: no cover - dependency-policy failure
        raise SchemaError(
            "jsonschema>=4.23 with Draft202012Validator and referencing is required; "
            "no later-dialect fallback is permitted"
        ) from exc

    if not hasattr(jsonschema, "Draft202012Validator"):
        raise SchemaError(
            "jsonschema Draft202012Validator is unavailable; install jsonschema==4.23.0"
        )
    try:
        from importlib.metadata import version as distribution_version

        installed = distribution_version("jsonschema")
        parts = tuple(int(part) for part in installed.split(".")[:2])
        if parts < (4, 23):
            raise SchemaError(
                f"jsonschema {installed} is too old; Draft 2020-12 support requires >=4.23"
            )
    except SchemaError:
        raise
    except Exception:
        # An importable Draft202012Validator plus referencing is sufficient when
        # distribution metadata is unavailable (for example a source checkout).
        pass

    import json

    schema_dir = find_schema_dir()
    paths = sorted(schema_dir.glob("*.schema.json"))
    schemas = {path.name: json.loads(path.read_text(encoding="utf-8")) for path in paths}
    if not schemas:
        raise SchemaError(f"no canonical schemas found in {schema_dir}")
    resources = []
    for name, schema in schemas.items():
        declared = schema.get("$schema")
        if declared != REQUIRED_SCHEMA_DIALECT:
            raise SchemaError(
                f"{name} declares dialect {declared!r}; required {REQUIRED_SCHEMA_DIALECT!r}"
            )
        sid = schema.get("$id", f"https://rhan.local/schemas/{name}")
        resources.append((sid, Resource.from_contents(schema)))
    registry = Registry().with_resources(resources)
    validators = {}
    for name, schema in schemas.items():
        try:
            Draft202012Validator.check_schema(schema)
        except Exception as exc:  # jsonschema.SchemaError
            raise SchemaError(f"{name} is not a valid Draft 2020-12 schema: {exc}") from exc
        stem = name.replace(".schema.json", "")
        validators[stem] = Draft202012Validator(
            schema, format_checker=FormatChecker(), registry=registry
        )
    _SCHEMA_CACHE = validators
    return validators


def validator_for(title: str) -> Any:
    key = _title_key(title)
    validators = schema_validators()
    if key not in validators:
        raise SchemaError(f"no canonical schema for {title!r}")
    return validators[key]


_TITLE_KEYS = {
    "ObservationRecord": "observation_record",
    "EvidenceFactor": "evidence_factor",
    "EvidenceGroup": "evidence_group",
    "EntityState": "entity_state",
    "AssociationBelief": "association_belief",
    "BeliefSnapshot": "belief_snapshot",
    "LagBoundaryCheckpoint": "lag_boundary_checkpoint",
    "ConflictRecord": "conflict_record",
    "StatePrediction": "state_prediction",
    "Decision": "decision",
    "AuditEntry": "audit_entry",
}


def _title_key(title: str) -> str:
    if title in _TITLE_KEYS:
        return _TITLE_KEYS[title]
    return title


def validate_mapping(value: Any, title: str) -> None:
    errors = sorted(validator_for(title).iter_errors(value), key=lambda e: list(e.path))
    if errors:
        first = errors[0]
        path = "/".join(str(part) for part in first.path)
        location = f" at {path}" if path else ""
        raise SchemaError(f"{title} schema violation{location}: {first.message}")


def validate(value: Any, title: str | None = None) -> bool:
    """Validate a record instance or a raw mapping against a canonical schema."""

    if isinstance(value, Contract):
        value.validate()
        return True
    if title is None:
        raise SchemaError("a schema title is required to validate a raw mapping")
    validate_mapping(jsonable(value), title)
    return True


def freeze(value: Any) -> Any:
    """Deep-freeze JSON-like data so immutable records cannot be mutated."""

    if isinstance(value, Mapping):
        return types.MappingProxyType({str(k): freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(freeze(v) for v in value)
    return value


def _build_value(annotation: Any, value: Any) -> Any:
    if value is None:
        return None
    origin = get_origin(annotation)
    if origin in (types.UnionType, Union):
        for arg in get_args(annotation):
            if arg is type(None):
                continue
            try:
                return _build_value(arg, value)
            except (TypeError, SchemaError, ValueError):
                continue
        return value
    if origin in (tuple, list):
        args = get_args(annotation)
        item_type = args[0] if args else Any
        return tuple(_build_value(item_type, item) for item in value)
    if isinstance(annotation, type) and issubclass(annotation, NestedRecord):
        if isinstance(value, annotation):
            return value
        if isinstance(value, Mapping):
            return annotation.from_dict(value)
    return value


def build_from_dict(cls: type["NestedRecord"], data: Mapping[str, Any]) -> "NestedRecord":
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for field in fields(cls):
        if field.name in data:
            kwargs[field.name] = _build_value(hints.get(field.name, Any), data[field.name])
    return cls(**kwargs)


@dataclass(frozen=True)
class NestedRecord:
    """Immutable nested value object; no separate external schema."""

    def __post_init__(self) -> None:
        for field in fields(self):
            object.__setattr__(self, field.name, freeze(getattr(self, field.name)))

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    def canonical_sha256(self) -> str:
        from rhan_atlas.serialization.canonical import sha256_bytes

        return sha256_bytes(self.canonical_bytes())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NestedRecord":
        if not isinstance(data, Mapping):
            raise SchemaError(f"{cls.__name__} must be built from a mapping")
        return build_from_dict(cls, data)


@dataclass(frozen=True)
class Contract(NestedRecord):
    """Immutable record bound to one of the 11 canonical JSON Schemas."""

    schema_title: ClassVar[str] = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.validate()

    def validate(self) -> None:
        if not self.schema_title:
            raise SchemaError(f"{type(self).__name__} has no schema title")
        validate_mapping(self.to_dict(), self.schema_title)

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    def canonical_sha256(self) -> str:
        from rhan_atlas.serialization.canonical import sha256_bytes

        return sha256_bytes(self.canonical_bytes())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Contract":
        if not isinstance(data, Mapping):
            raise SchemaError(f"{cls.__name__} must be built from a mapping")
        validate_mapping(jsonable(data), cls.schema_title)
        return build_from_dict(cls, data)


__all__ = [
    "Contract",
    "NestedRecord",
    "REQUIRED_JSONSCHEMA_VERSION",
    "REQUIRED_SCHEMA_DIALECT",
    "SCHEMA_TITLES",
    "find_schema_dir",
    "freeze",
    "schema_validators",
    "validate",
    "validate_mapping",
    "validator_for",
]
