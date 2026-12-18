"""Exception hierarchy. Every failure that must not be silently ignored has its own type."""
from __future__ import annotations


class RHANError(Exception):
    """Base class."""


class ProvenanceError(RHANError):
    """A record with the wrong provenance type was offered where it is not allowed
    (e.g. a PREDICTED state offered to the OBSERVED evidence ledger)."""


class IntegrityError(RHANError):
    """Hash/anchor/MAC verification failed."""


class LeakageError(RHANError):
    """A split, target or policy view violated an isolation rule."""


class ReliabilityClaimError(RHANError):
    """Code asked for a 'calibrated'/'validated' claim that has no passed certificate."""


class BudgetExceeded(RHANError):
    """An observation budget was exceeded."""


class ResumeError(RHANError):
    """A checkpoint cannot safely resume the requested run."""


class ConfigError(RHANError):
    """Invalid or inconsistent configuration."""


class DataAuditError(RHANError):
    """Dataset layout, label, split or licence audit failed."""


class GateError(RHANError):
    """Misuse of a scientific gate (e.g. reading the sealed test partition before the gate spec is frozen)."""


class DependencyUnavailable(RHANError):
    """An optional dependency (e.g. ``transformers``) needed by a specific adapter is not installed."""


class ProposalParseError(RHANError):
    """A reasoning model's output could not be parsed into a well-formed proposal."""


class ApprovalRequired(RHANError):
    """An action that needs explicit human approval (e.g. an experiment on a real, non-simulated system) was attempted without it."""


class StageBlocked(RHANError):
    """A pipeline stage cannot run (missing upstream stage, missing data it needs, or an unmet precondition)."""
