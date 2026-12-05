"""Wave 3 proposition compiler.

The compiler turns one calibrated measurement into a proposition-scoped factor or
a distributional geometry measurement.  It never applies the factor to a posterior
and never fabricates an evidence-dependence group.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from rhan_atlas.contracts import EvidenceFactor, FactorCertificate, Scope
from rhan_atlas.evidence.semantics import (
    factor_certificate_payload_sha256,
    validate_neutral_certificate,
)
from rhan_atlas.perception.calibration import CalibrationArtifact, CalibrationError, CalibrationRegistry
from rhan_atlas.perception.ontology import (
    HEAD_TO_PROPOSITION,
    ONTOLOGY_VERSION,
    UnsupportedProposition,
    get_proposition,
    require_compilable,
    require_ontology_vocabulary,
    validate_ontology_version,
)
from rhan_atlas.perception.types import GeometryMeasurement

FACTOR_COMPILER_VERSION = "wave3-factor-compiler-v1"
FACTOR_NAMESPACE = uuid.UUID("f7c32784-1d9e-5f4d-a6dc-4ec1d2f9f2b7")
PROPOSITION_TO_HEAD = {proposition: head for head, proposition in HEAD_TO_PROPOSITION.items()}


@dataclass(frozen=True)
class CompilationResult:
    proposition: str
    ontology_version: str
    measurement_source: str
    observation_ids: tuple[str, ...]
    calibration_version: str | None
    status: str
    factor: EvidenceFactor | None
    reason: str | None


class FactorCompiler:
    """Compile calibrated head outputs into finite evidence factors."""

    def __init__(self, registry: CalibrationRegistry | None = None) -> None:
        self.registry = registry or CalibrationRegistry()

    def _factor_id(self, *, observation_id: str, proposition: str, version: str) -> str:
        return str(
            uuid.uuid5(
                FACTOR_NAMESPACE,
                f"factor|{observation_id}|{proposition}|{version}",
            )
        )

    def compile_categorical(
        self,
        *,
        proposition: str,
        logits: Sequence[float] | np.ndarray,
        scope: Scope,
        group_id: str,
        source_observation: str,
        acquisition_id: str | None,
        observation_ids: Sequence[str],
        artifact: CalibrationArtifact | None = None,
        neutral_certificate: FactorCertificate | None = None,
        ontology_version: str = ONTOLOGY_VERSION,
        dependence_class: str = "unknown",
    ) -> CompilationResult:
        validate_ontology_version(ontology_version)
        spec = require_compilable(proposition)
        if proposition not in PROPOSITION_TO_HEAD:
            raise UnsupportedProposition(f"{proposition} is not a categorical Wave 3 factor")
        head = PROPOSITION_TO_HEAD[proposition]
        selected = artifact or self.registry.get(head)
        if selected.head != head:
            raise CalibrationError(f"{proposition} requires a {head} calibration artifact")
        if selected.ontology_version != ontology_version:
            raise UnsupportedProposition(
                f"calibration ontology {selected.ontology_version!r} cannot be reinterpreted "
                f"under {ontology_version!r}"
            )
        if tuple(selected.class_vocabulary) != require_ontology_vocabulary(
            proposition, spec.states
        ):
            raise UnsupportedProposition(
                f"calibration vocabulary for {head} does not match {proposition}"
            )
        observations = tuple(str(value) for value in observation_ids)
        if source_observation not in observations:
            raise ValueError("observation_ids must include source_observation")
        if not group_id:
            raise ValueError("group_id is required; the compiler does not invent dependence groups")
        if not selected.is_calibrated:
            return CompilationResult(
                proposition=proposition,
                ontology_version=ontology_version,
                measurement_source=spec.measurement_source,
                observation_ids=observations,
                calibration_version=None,
                status="UNCALIBRATED",
                factor=None,
                reason=selected.reason or "no validation-fitted calibration artifact",
            )
        values = np.asarray(logits, dtype=float)
        if values.ndim != 1 or len(values) != len(selected.class_vocabulary):
            raise ValueError("logits must be a vector matching the calibration vocabulary")
        if not np.all(np.isfinite(values)):
            raise ValueError("logits must be finite")
        probabilities = selected.apply(values.reshape(1, -1))[0]
        prior = np.asarray(selected.prior, dtype=float) if selected.prior is not None else np.full(
            len(probabilities), 1.0 / len(probabilities)
        )
        if prior.shape != probabilities.shape or np.any(prior <= 0) or not np.all(np.isfinite(prior)):
            raise CalibrationError("the stored sampling prior must be a positive vector matching states")
        prior = prior / prior.sum()
        # p(h | measurement) / p_train(h) is the likelihood factor up to a common
        # constant.  Normalizing that common constant preserves every likelihood
        # ratio and makes the factor numerically well behaved.
        log_likelihoods = np.log(np.clip(probabilities, 1e-12, 1.0)) - np.log(prior)
        log_likelihoods -= np.logaddexp.reduce(log_likelihoods)
        factor_id = self._factor_id(
            observation_id=source_observation,
            proposition=proposition,
            version=selected.calibration_version,
        )
        base = EvidenceFactor(
            factor_id=factor_id,
            group_id=group_id,
            schema_version="1.0",
            proposition=proposition,
            scope=scope,
            state_vocabulary=tuple(selected.class_vocabulary),
            log_likelihoods=tuple(float(value) for value in log_likelihoods),
            calibration_version=selected.calibration_version,
            quality=None,
            reliability=None,
            informativeness=float(abs(log_likelihoods[0] - log_likelihoods[1]))
            if len(log_likelihoods) > 1
            else None,
            source_observation=source_observation,
            acquisition_id=acquisition_id,
            dependence_class=dependence_class,
            neutral=False,
            certificate=None,
            producer_version=FACTOR_COMPILER_VERSION,
        )
        if neutral_certificate is not None:
            neutral = replace(base, neutral=True, certificate=neutral_certificate)
            check = validate_neutral_certificate(neutral)
            if not check.valid:
                return CompilationResult(
                    proposition=proposition,
                    ontology_version=ontology_version,
                    measurement_source=spec.measurement_source,
                    observation_ids=observations,
                    calibration_version=selected.calibration_version,
                    status="INVALID_CERTIFICATE",
                    factor=None,
                    reason=check.reason,
                )
            base = neutral
        return CompilationResult(
            proposition=proposition,
            ontology_version=ontology_version,
            measurement_source=spec.measurement_source,
            observation_ids=observations,
            calibration_version=selected.calibration_version,
            status="COMPILED",
            factor=base,
            reason=None,
        )

    def compile_binary_llr(
        self,
        *,
        proposition: str,
        log_likelihood_ratio: float,
        scope: Scope,
        group_id: str,
        source_observation: str,
        acquisition_id: str | None,
        observation_ids: Sequence[str],
        calibration_version: str,
        dependence_class: str = "unknown",
        ontology_version: str = ONTOLOGY_VERSION,
    ) -> CompilationResult:
        """Compile a caller-supplied calibrated LLR for a binary proposition.

        This is used only for ``same_entity``.  No association head is invented;
        the caller must supply the calibrated LLR and its version.
        """

        validate_ontology_version(ontology_version)
        if proposition != "same_entity":
            raise UnsupportedProposition("binary compilation is limited to same_entity")
        if not math.isfinite(log_likelihood_ratio):
            raise ValueError("log_likelihood_ratio must be finite")
        spec = get_proposition(proposition)
        observations = tuple(str(value) for value in observation_ids)
        if source_observation not in observations:
            raise ValueError("observation_ids must include source_observation")
        if not group_id or not calibration_version:
            raise ValueError("group_id and calibration_version are required")
        # The common normalization constant cancels in the likelihood ratio.
        half = 0.5 * float(log_likelihood_ratio)
        normalized = (-half, half)
        normalization = float(np.logaddexp(normalized[0], normalized[1]))
        log_likelihoods = (normalized[0] - normalization, normalized[1] - normalization)
        factor = EvidenceFactor(
            factor_id=self._factor_id(
                observation_id=source_observation,
                proposition=proposition,
                version=calibration_version,
            ),
            group_id=group_id,
            schema_version="1.0",
            proposition=proposition,
            scope=scope,
            state_vocabulary=("0", "1"),
            log_likelihoods=log_likelihoods,
            calibration_version=calibration_version,
            quality=None,
            reliability=None,
            informativeness=abs(float(log_likelihood_ratio)),
            source_observation=source_observation,
            acquisition_id=acquisition_id,
            dependence_class=dependence_class,
            neutral=False,
            certificate=None,
            producer_version=FACTOR_COMPILER_VERSION,
        )
        return CompilationResult(
            proposition=proposition,
            ontology_version=ontology_version,
            measurement_source=spec.measurement_source,
            observation_ids=observations,
            calibration_version=calibration_version,
            status="COMPILED",
            factor=factor,
            reason=None,
        )

    def compile_geometry(
        self,
        *,
        mean: Sequence[float] | np.ndarray,
        log_variance: Sequence[float] | np.ndarray,
        source_observation: str,
        encoder_version: str,
        preprocess_version: str,
        ontology_version: str = ONTOLOGY_VERSION,
    ) -> GeometryMeasurement:
        validate_ontology_version(ontology_version)
        mean_array = np.asarray(mean, dtype=float).reshape(-1)
        variance_array = np.asarray(log_variance, dtype=float).reshape(-1)
        if mean_array.shape != (4,) or variance_array.shape != (4,):
            raise ValueError("image geometry needs four box parameters and four log variances")
        if not np.all(np.isfinite(mean_array)) or not np.all(np.isfinite(variance_array)):
            raise ValueError("geometry values must be finite")
        if mean_array[2] <= 0 or mean_array[3] <= 0:
            raise ValueError("geometry width and height must be positive")
        import torch

        return GeometryMeasurement(
            mean=torch.tensor(mean_array, dtype=torch.float32),
            log_variance=torch.tensor(variance_array, dtype=torch.float32),
            observation_id=source_observation,
            encoder_version=encoder_version,
            preprocess_version=preprocess_version,
            ontology_version=ontology_version,
        )


def factor_with_neutral_certificate(
    factor: EvidenceFactor,
    *,
    certificate_id: str,
    method: str,
    issuer: str,
    issued_at: str,
    valid_until: str | None = None,
) -> EvidenceFactor:
    """Build a neutral factor and its matching payload certificate.

    This helper is for tests and controlled certificate generation; it does not
    bypass payload validation.
    """

    neutral = replace(
        factor,
        neutral=True,
        certificate=FactorCertificate(
            certificate_id=certificate_id,
            method=method,
            issuer=issuer,
            issued_at=issued_at,
            payload_sha256="0" * 64,
            valid_until=valid_until,
            scope_factor_ids=(factor.factor_id,),
        ),
    )
    payload = factor_certificate_payload_sha256(neutral)
    certificate = FactorCertificate(
        certificate_id=certificate_id,
        method=method,
        issuer=issuer,
        issued_at=issued_at,
        payload_sha256=payload,
        valid_until=valid_until,
        scope_factor_ids=(factor.factor_id,),
    )
    return replace(neutral, certificate=certificate)
