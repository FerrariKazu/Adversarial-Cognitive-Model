"""Data-only evidence semantics for Wave 1.

This module does not compile likelihoods from observations and does not apply a
posterior update.  It represents the canonical factor/group/dependence records
and evaluates the exact local contribution of an already-supplied factor:

* a non-neutral factor contributes its stated log likelihood once;
* a neutral factor contributes exactly ``0.0`` only when its certificate is valid
  for that factor id and payload;
* an invalid neutral certificate is never silently treated as neutral; the stated
  likelihood is used and the invalid status is reported.

Dependent groups are represented by ``EvidenceGroup``.  They are never expanded
into a product of independent factors here.

The missed-detection value is a structural zero assignment cost from
``MURTY_ASSIGNMENT.md``.  It is not a calibrated ``p_D``, visibility factor, or
empirical detection probability.  No calibrated miss likelihood is defined in
Wave 1; ``calibrated_missed_detection_log_mass`` fails closed instead of inventing
one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

from rhan_atlas.contracts import EvidenceFactor, EvidenceGroup, FactorCertificate, Scope
from rhan_atlas.contracts import NestedRecord
from rhan_atlas.errors import UnsupportedCapability, ValidationError
from rhan_atlas.serialization.canonical import sha256_canonical

NEUTRAL_CERTIFICATE_VALID = "VALID"
NEUTRAL_CERTIFICATE_INVALID = "INVALID"
NEUTRAL_CERTIFICATE_NOT_REQUIRED = "NOT_REQUIRED"


@dataclass(frozen=True)
class DependenceCertificate(NestedRecord):
    certificate_id: str
    method: str
    issuer: str
    issued_at: str
    payload_sha256: str
    valid_until: str | None
    scope_factor_ids: tuple[str, ...]


@dataclass(frozen=True)
class DependenceRecord(NestedRecord):
    relation_id: str
    factor_ids: tuple[str, ...]
    relation_type: str
    source_group: str | None
    shared_latent: Mapping[str, Any] | None
    dependence_strength: float | None
    identified: bool
    certificate: DependenceCertificate | None
    evidence_refs: tuple[str, ...]
    version: str

    @property
    def is_unknown(self) -> bool:
        return self.relation_type == "unknown"

    @property
    def can_supply_joint_likelihood(self) -> bool:
        return (
            not self.is_unknown
            and self.relation_type != "near_duplicate"
            and self.certificate is not None
            and self.identified
        )


@dataclass(frozen=True)
class CertificateCheck(NestedRecord):
    valid: bool
    status: str
    reason: str | None


@dataclass(frozen=True)
class FactorContribution(NestedRecord):
    factor_id: str
    proposition: str
    state: str
    log_mass: float
    neutral_applied: bool
    certificate_status: str
    certificate_reason: str | None


@dataclass(frozen=True)
class AssignmentFactorContribution(NestedRecord):
    assignment_id: str
    factor_id: str
    log_mass: float
    applied_once: bool = True


@dataclass(frozen=True)
class MissedDetectionBaseline(NestedRecord):
    """The accepted structural zero-cost missed-detection baseline.

    Canonical source: ``MURTY_ASSIGNMENT.md`` §Missed-detection baseline.  The
    dummy-to-entity cost is exactly zero.  This is a structural convention about
    the assignment matrix, **not** an empirical detection probability, not a
    calibrated ``p_D``, and not a visibility-dependent miss factor.

    ``detection_probability`` is therefore ``None`` and ``calibrated`` is
    ``False``.  A future calibrated miss model must arrive as an explicit,
    versioned edge cost/factor with its own specification; it must not reuse this
    baseline or infer a probability from ``log_mass == 0``.
    """

    log_mass: float = 0.0
    kind: str = "STRUCTURAL_ZERO_BASELINE_NOT_P_D"
    calibrated: bool = False
    detection_probability: float | None = None
    version: str = "1.0"
    source: str = "MURTY_ASSIGNMENT.md#missed-detection-baseline"

    @property
    def is_calibrated(self) -> bool:
        return self.calibrated

    @property
    def is_empirical_detection_probability(self) -> bool:
        return False


def _parse_timestamp(value: str, field: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationError(f"{field} must be an ISO-8601 date-time") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def factor_certificate_payload_sha256(factor: EvidenceFactor) -> str:
    """Canonical payload hash used by a factor's neutral certificate.

    The certificate itself is excluded to avoid a self-reference; the factor's
    ``neutral`` flag and all likelihood/scope fields are included.
    """

    payload = factor.to_dict()
    payload["certificate"] = None
    return sha256_canonical(payload)


def validate_neutral_certificate(
    factor: EvidenceFactor,
    *,
    now_ns: int | None = None,
) -> CertificateCheck:
    """Check a neutral certificate exactly; never assume validity on failure."""

    if not factor.neutral:
        return CertificateCheck(
            valid=False,
            status=NEUTRAL_CERTIFICATE_NOT_REQUIRED,
            reason="factor is not neutral",
        )
    certificate = factor.certificate
    if certificate is None:
        return CertificateCheck(False, NEUTRAL_CERTIFICATE_INVALID, "missing certificate")
    if not isinstance(certificate, FactorCertificate):
        return CertificateCheck(
            False, NEUTRAL_CERTIFICATE_INVALID, "certificate is not a typed FactorCertificate"
        )
    if factor.factor_id not in certificate.scope_factor_ids:
        return CertificateCheck(
            False, NEUTRAL_CERTIFICATE_INVALID, "factor id is outside certificate scope"
        )
    expected = factor_certificate_payload_sha256(factor)
    if certificate.payload_sha256 != expected:
        return CertificateCheck(
            False, NEUTRAL_CERTIFICATE_INVALID, "certificate payload_sha256 mismatch"
        )
    try:
        _parse_timestamp(certificate.issued_at, "issued_at")
        if certificate.valid_until is not None:
            valid_until = _parse_timestamp(certificate.valid_until, "valid_until")
            if now_ns is None:
                now = datetime.now(timezone.utc)
            else:
                now = datetime.fromtimestamp(now_ns / 1_000_000_000, tz=timezone.utc)
            if now > valid_until:
                return CertificateCheck(
                    False, NEUTRAL_CERTIFICATE_INVALID, "certificate expired"
                )
    except ValidationError as exc:
        return CertificateCheck(False, NEUTRAL_CERTIFICATE_INVALID, str(exc))
    return CertificateCheck(True, NEUTRAL_CERTIFICATE_VALID, None)


def factor_log_contribution(
    factor: EvidenceFactor,
    state: str | int,
    *,
    now_ns: int | None = None,
) -> FactorContribution:
    """Return the factor's exact local log contribution for one state."""

    if isinstance(state, int) and not isinstance(state, bool):
        if state < 0 or state >= len(factor.state_vocabulary):
            raise ValidationError(f"state index {state} is outside the factor vocabulary")
        index = state
        state = factor.state_vocabulary[index]
    else:
        try:
            index = factor.state_vocabulary.index(state)
        except ValueError as exc:
            raise ValidationError(f"state {state!r} is not in the factor vocabulary") from exc
    likelihood = float(factor.log_likelihoods[index])
    if factor.neutral:
        check = validate_neutral_certificate(factor, now_ns=now_ns)
        if check.valid:
            return FactorContribution(
                factor_id=factor.factor_id,
                proposition=factor.proposition,
                state=state,
                log_mass=0.0,
                neutral_applied=True,
                certificate_status=check.status,
                certificate_reason=None,
            )
        return FactorContribution(
            factor_id=factor.factor_id,
            proposition=factor.proposition,
            state=state,
            log_mass=likelihood,
            neutral_applied=False,
            certificate_status=check.status,
            certificate_reason=check.reason,
        )
    return FactorContribution(
        factor_id=factor.factor_id,
        proposition=factor.proposition,
        state=state,
        log_mass=likelihood,
        neutral_applied=False,
        certificate_status=NEUTRAL_CERTIFICATE_NOT_REQUIRED,
        certificate_reason=None,
    )


def factor_log_vector(
    factor: EvidenceFactor,
    *,
    now_ns: int | None = None,
) -> tuple[FactorContribution, ...]:
    return tuple(
        factor_log_contribution(factor, state, now_ns=now_ns)
        for state in factor.state_vocabulary
    )


def group_is_joint(group: EvidenceGroup) -> bool:
    """A dependent group is one joint factor, never a product of marginals."""

    return group.dependence != "independent"


def validate_group_semantics(group: EvidenceGroup) -> None:
    if group.dependence == "unknown":
        if group.joint_model is not None:
            raise ValidationError("unknown dependence may not assert a joint model")
        if group.sensitivity is None:
            raise ValidationError("unknown dependence requires a sensitivity model set")
    if group.joint_model is not None and not group.joint_model.get("verified", False):
        raise ValidationError("an unverified joint model cannot be used as a joint likelihood")
    if group.dependence in {"exact_duplicate"} and len(group.factor_ids) < 1:
        raise ValidationError("an exact-duplicate group must reference at least one factor")


def validate_scope(scope: Scope) -> None:
    if scope.epoch < 0:
        raise ValidationError("scope epoch must be non-negative")
    if len(scope.entities) != len(set(scope.entities)):
        raise ValidationError("scope entities must be unique")


def validate_existence_probability(value: float) -> float:
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValidationError("existence probability must be finite in [0, 1]")
    return float(value)


def missed_entities(
    active_entity_ids: tuple[str, ...] | list[str],
    detection_to_entity: Mapping[str, str | None],
) -> tuple[str, ...]:
    observed = {entity for entity in detection_to_entity.values() if entity is not None}
    return tuple(sorted(entity for entity in active_entity_ids if entity not in observed))


def missed_detection_log_mass() -> float:
    """Return the canonical structural baseline, exactly zero.

    Do not interpret this value as ``log p_D`` or as evidence that a missed
    detection is probability one.  It is the accepted zero assignment cost for a
    dummy row in the initial profile.
    """

    return MissedDetectionBaseline().log_mass


def missed_detection_interpretation() -> str:
    return (
        "STRUCTURAL_ZERO_BASELINE_NOT_P_D: zero assignment cost for an active "
        "entity with no detection; no empirical p_D or visibility model is defined"
    )


def calibrated_missed_detection_log_mass(*_args: Any, **_kwargs: Any) -> float:
    """Explicitly refuse to invent a calibrated missed-detection likelihood.

    The canonical Wave 1 specification defines only the structural zero
    baseline.  A calibrated ``p_D``/visibility model requires a future,
    versioned specification and edge cost; this function exists so downstream
    code fails closed instead of silently reinterpreting zero as a probability.
    """

    raise UnsupportedCapability("calibrated_missed_detection")


__all__ = [
    "AssignmentFactorContribution",
    "CertificateCheck",
    "DependenceCertificate",
    "DependenceRecord",
    "FactorContribution",
    "MissedDetectionBaseline",
    "NEUTRAL_CERTIFICATE_INVALID",
    "NEUTRAL_CERTIFICATE_NOT_REQUIRED",
    "NEUTRAL_CERTIFICATE_VALID",
    "factor_certificate_payload_sha256",
    "factor_log_contribution",
    "factor_log_vector",
    "group_is_joint",
    "calibrated_missed_detection_log_mass",
    "missed_detection_interpretation",
    "missed_detection_log_mass",
    "missed_entities",
    "validate_existence_probability",
    "validate_group_semantics",
    "validate_neutral_certificate",
    "validate_scope",
]
