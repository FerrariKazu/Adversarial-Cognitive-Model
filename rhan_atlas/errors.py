"""RHAN-ATLAS exception hierarchy.

The hierarchy follows ``11_SOFTWARE_ENGINEERING/ERROR_HANDLING.md``.  Expected
mathematical failures (assignment tail, budget, numerical) are represented as
status/result objects elsewhere; these exceptions are for contract, integrity,
and unsupported-capability failures at component boundaries.
"""

from __future__ import annotations

from typing import Any


class RhanError(Exception):
    """Base class for all RHAN-ATLAS errors."""


class SchemaError(RhanError):
    """A record does not match its canonical JSON Schema or semantic contract."""


class ValidationError(SchemaError):
    """A value is structurally typed but semantically invalid."""


class IncompleteInference(RhanError):
    """Inference stopped without its full guarantee; carries a status."""

    def __init__(self, status: Any):
        self.status = status
        super().__init__(f"incomplete inference: {status!r}")


class BudgetExceeded(RhanError):
    """A configured computational budget was exhausted."""

    def __init__(self, budget: Any):
        self.budget = budget
        super().__init__(f"budget exceeded: {budget!r}")


class NumericalError(RhanError):
    """A numerical operation failed in a named component."""

    def __init__(self, component: str, detail: str = ""):
        self.component = component
        self.detail = detail
        message = f"numerical error in {component}"
        if detail:
            message += f": {detail}"
        super().__init__(message)


class UnsupportedCapability(RhanError):
    """A capability is specified but not implemented at this wave."""

    def __init__(self, capability: str):
        self.capability = capability
        super().__init__(f"unsupported capability: {capability}")


class IntegrityError(RhanError):
    """A hash, version, chain, or checkpoint integrity check failed."""


class ConfigError(RhanError):
    """Typed runtime configuration is invalid."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


__all__ = [
    "BudgetExceeded",
    "ConfigError",
    "IncompleteInference",
    "IntegrityError",
    "NumericalError",
    "RhanError",
    "SchemaError",
    "UnsupportedCapability",
    "ValidationError",
]
