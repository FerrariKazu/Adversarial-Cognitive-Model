"""Validated configuration objects.

Configs are frozen dataclasses with a canonical hash.  Fields listed in ``RUNTIME_FIELDS`` (paths,
worker counts, upload targets, session limits) are excluded from the *experiment identity* hash - at ANY depth of
a nested dict, so ``data: {data_root: ...}`` or ``train: {checkpoint_every_steps: ...}`` inside a stage config are
runtime too - so that Kaggle, Colab and local runs of the same experiment share an identity (mirrors Stage 0A's convention).
"""
from __future__ import annotations

import json
import numbers
import re
import typing
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Dict, Mapping, Type, TypeVar

from .errors import ConfigError
from .hashing import sha256_obj

T = TypeVar("T", bound="BaseConfig")

RUNTIME_FIELDS = frozenset({
    "data_root", "cache_root", "output_root", "work_root", "num_workers", "hf_repo", "hf_repos", "storage_backend",
    "checkpoint_every_steps", "log_every_steps", "max_session_seconds", "session_safety_s", "device", "num_gpus", "verbose",
})


def strip_runtime(obj: Any) -> Any:
    """``obj`` without any ``RUNTIME_FIELDS`` key, at every depth of nested dicts / lists."""
    if isinstance(obj, dict):
        return {k: strip_runtime(v) for k, v in obj.items() if k not in RUNTIME_FIELDS}
    if isinstance(obj, (list, tuple)):
        return [strip_runtime(v) for v in obj]
    return obj


_NUMERIC_TEXT = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+")


def _bad(where: str, expected: str, value: Any) -> ConfigError:
    hint = " (PyYAML reads `1e-3` as TEXT: write 1.0e-3 or 0.001)" if isinstance(value, str) and _NUMERIC_TEXT.fullmatch(value.strip()) else ""
    return ConfigError(f"{where}: expected {expected}, got {type(value).__name__} {value!r}{hint}")


def check_type(value: Any, tp: Any, where: str) -> None:
    """Raise ConfigError if ``value`` is not of annotated type ``tp``.  Strict about the mistakes that matter in a hand-edited YAML (a string where a number is
    expected, a number where a boolean is, a scalar where a list is) and silent about annotations it does not understand: no false alarms."""
    if tp is Any or tp is object:
        return
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin is typing.Union:
        if value is None and type(None) in args:
            return
        members = [a for a in args if a is not type(None)]
        errors = []
        for a in members:
            try:
                check_type(value, a, where)
                return
            except ConfigError as e:
                errors.append(e)
        if errors:
            raise errors[0] if len(errors) == 1 else _bad(where, " or ".join(_name(a) for a in members), value)
        raise _bad(where, "a value", value)
    if tp is type(None):
        if value is not None:
            raise _bad(where, "null", value)
        return
    if tp is bool:
        if not isinstance(value, bool):
            raise _bad(where, "true/false", value)
        return
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise _bad(where, "an integer", value)
        return
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise _bad(where, "a number", value)
        return
    if tp is str:
        if not isinstance(value, str):
            raise _bad(where, "a string", value)
        return
    if origin is typing.Literal:
        if value not in args:
            raise _bad(where, f"one of {list(args)}", value)
        return
    if origin in (tuple, list) or tp in (tuple, list):
        if not isinstance(value, (list, tuple)):
            raise _bad(where, "a list", value)
        if origin is tuple and args and not (len(args) == 2 and args[1] is Ellipsis):
            if len(value) != len(args):
                raise _bad(where, f"a list of {len(args)} items", value)
            for i, (v, a) in enumerate(zip(value, args)):
                check_type(v, a, f"{where}[{i}]")
        elif args:
            for i, v in enumerate(value):
                check_type(v, args[0], f"{where}[{i}]")
        return
    if origin in (dict, Mapping, typing.Mapping) or tp in (dict, Mapping):
        if not isinstance(value, Mapping):
            raise _bad(where, "a mapping (key: value pairs)", value)
        if len(args) == 2:
            for k, v in value.items():
                check_type(k, args[0], f"{where} key {k!r}")
                check_type(v, args[1], f"{where}[{k!r}]")
        return
    if isinstance(tp, type) and is_dataclass(tp):
        if not isinstance(value, (Mapping, tp)):
            raise _bad(where, f"a mapping for {tp.__name__}", value)
        return
    # anything else (callables, forward references, protocols ...) is not ours to judge


def _name(tp: Any) -> str:
    return getattr(tp, "__name__", str(tp))


@dataclass(frozen=True)
class BaseConfig:
    """Base for all configs: validation hook, canonical hash, load/save."""

    def validate(self) -> None:  # pragma: no cover - overridden
        return None

    def __post_init__(self):
        self.validate()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def identity_dict(self) -> Dict[str, Any]:
        d = strip_runtime(self.to_dict())
        # Fields added after a run was started and left at their default do not change that run's identity (a V1 run stays resumable by V2 code).
        for name in getattr(type(self), "OMIT_IF_DEFAULT", ()):
            f = next(f for f in fields(self) if f.name == name)
            if name in d and getattr(self, name) == f.default:
                d.pop(name)
        return d

    def identity_hash(self) -> str:
        return sha256_obj({"type": type(self).__name__, "cfg": self.identity_dict()})[:16]

    def with_overrides(self: T, **kw) -> T:
        return replace(self, **kw)

    @classmethod
    def from_dict(cls: Type[T], d: Dict[str, Any]) -> T:
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ConfigError(f"{cls.__name__}: unknown fields {sorted(unknown)}")
        try:
            hints = typing.get_type_hints(cls)
        except Exception:                                                               # an annotation that cannot be resolved: skip checking this class
            hints = {}
        kw = {}
        for f in fields(cls):
            if f.name in d:
                v = d[f.name]
                if isinstance(v, list):
                    v = tuple(v)
                if f.name in hints:
                    check_type(v, hints[f.name], f"{cls.__name__}.{f.name}")
                kw[f.name] = v
        return cls(**kw)

    @classmethod
    def load(cls: Type[T], path: str | Path, **overrides) -> T:
        d = read_config_file(path)
        d.update(overrides)
        return cls.from_dict(d)

    def save(self, path: str | Path) -> None:
        from .hashing import atomic_write_text
        atomic_write_text(path, json.dumps(self.to_dict(), indent=2, sort_keys=True, default=list))


def read_config_file(path: str | Path) -> Dict[str, Any]:
    """A YAML or JSON mapping from disk; every way this can go wrong is a ConfigError that names the file (never a bare traceback)."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as e:
        raise ConfigError(f"cannot read the config file {p}: {e.strerror or e}") from e
    try:
        if p.suffix in (".yaml", ".yml"):
            import yaml
            d = yaml.safe_load(text)
        else:
            d = json.loads(text)
    except Exception as e:                                                              # yaml.YAMLError, json.JSONDecodeError, UnicodeDecodeError
        first = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
        raise ConfigError(f"{p} is not valid {'YAML' if p.suffix in ('.yaml', '.yml') else 'JSON'}: {first}") from e
    if d is None:
        return {}
    if not isinstance(d, dict):
        raise ConfigError(f"{p}: the top level must be a mapping (key: value pairs), got {type(d).__name__}")
    return d


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)
