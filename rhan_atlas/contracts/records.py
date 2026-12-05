"""Typed, immutable bindings for the 11 canonical RHAN-ATLAS records.

Fields intentionally mirror the JSON Schemas in ``RHAN-ATLAS/12_SCHEMAS``.  The
schemas remain authoritative; constructing a record validates against the
canonical schema.  Nested value objects are typed where they cross a contract
boundary (for example ``BeliefSnapshot.entities`` contains ``EntityState``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Mapping

from rhan_atlas.contracts.base import Contract, NestedRecord
from rhan_atlas.errors import ValidationError


# ---------------------------------------------------------------------------
# Shared value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IdentityAlternative(NestedRecord):
    entity_id: str
    weight: float


@dataclass(frozen=True)
class SpatialState(NestedRecord):
    mean: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]
    sqrt_covariance: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class Uncertainty(NestedRecord):
    state: float | None
    model: float | None
    calibration: float | None
    dependence: float | None


@dataclass(frozen=True)
class Scope(NestedRecord):
    entities: tuple[str, ...]
    epoch: int


@dataclass(frozen=True)
class EvidenceQuality(NestedRecord):
    score: float | None
    source: str


@dataclass(frozen=True)
class FactorCertificate(NestedRecord):
    certificate_id: str
    method: str
    issuer: str
    issued_at: str
    payload_sha256: str
    valid_until: str | None
    scope_factor_ids: tuple[str, ...]


@dataclass(frozen=True)
class AssignmentProjection(NestedRecord):
    """Detection projection with private birth/clutter slots.

    ``missed_entities`` is a structural projection of active entities that
    received no detection.  It carries no ``p_D``, visibility, or calibrated
    missed-detection likelihood; see ``evidence.MissedDetectionBaseline``.
    """

    detection_to_entity: Mapping[str, str | None]
    births: tuple[str, ...]
    clutter: tuple[str, ...]
    missed_entities: tuple[str, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        detections = set(self.detection_to_entity)
        if len(self.births) != len(set(self.births)):
            raise ValidationError("birth entries must be unique")
        if len(self.clutter) != len(set(self.clutter)):
            raise ValidationError("clutter entries must be unique")
        if len(self.missed_entities) != len(set(self.missed_entities)):
            raise ValidationError("missed entities must be unique")
        if not set(self.births).issubset(detections):
            raise ValidationError("birth slots must be private to a detection row")
        if not set(self.clutter).issubset(detections):
            raise ValidationError("clutter slots must be private to a detection row")
        if set(self.births) & set(self.clutter):
            raise ValidationError("one detection cannot be both birth and clutter")
        observed = [entity for entity in self.detection_to_entity.values() if entity is not None]
        if len(observed) != len(set(observed)):
            raise ValidationError("an entity may receive at most one detection")
        if set(observed) & set(self.missed_entities):
            raise ValidationError("a detected entity cannot also be marked missed")


@dataclass(frozen=True)
class AssignmentHypothesis(NestedRecord):
    assignment_id: str
    assignment: AssignmentProjection
    log_weight: float
    rank: int
    tail_bound: float | None


@dataclass(frozen=True)
class Budget(NestedRecord):
    assignments_evaluated: int
    search_nodes_expanded: int
    computations_used: int
    requests_used: int


@dataclass(frozen=True)
class AssociationStatus(NestedRecord):
    state: str
    reason: str | None
    assignment_tail_bound: float | None
    ess: float
    n_particles: int
    resampled: bool
    diversity_status: str
    budget: Budget


@dataclass(frozen=True)
class BeliefInferenceStatus(NestedRecord):
    state: str
    reason: str | None
    assignment_tail_bound: float | None
    ess: float
    n_particles: int
    resampled: bool
    mh_performed: bool
    rejuvenation_acceptance: tuple[float, ...] | None
    unique_discrete_histories: int
    diversity_status: str
    budget: Budget


@dataclass(frozen=True)
class Timestamp(NestedRecord):
    start_ns: int
    end_ns: int


@dataclass(frozen=True)
class FilterState(NestedRecord):
    n_particles: int
    path: str
    sha256: str
    weights_sha256: str
    ess: float
    resampled: bool
    rejuvenation_acceptance: tuple[float, ...] | None


@dataclass(frozen=True)
class SmoothedState(NestedRecord):
    lag_start_epoch: int
    lag_end_epoch: int
    path: str
    sha256: str
    unique_ancestors_min: int
    diversity_status: str


@dataclass(frozen=True)
class FileRef(NestedRecord):
    path: str
    sha256: str


@dataclass(frozen=True)
class ParticlesRef(NestedRecord):
    path: str
    n: int
    sha256: str
    weights_sha256: str


@dataclass(frozen=True)
class ModelVersions(NestedRecord):
    encoder: str
    factor: str
    transition: str
    ontology: str


@dataclass(frozen=True)
class LagWindow(NestedRecord):
    start_epoch: int
    end_epoch: int
    checkpoint_epoch: int | None
    dropped_through_epoch: int | None


@dataclass(frozen=True)
class SceneRelation(NestedRecord):
    relation_id: str
    subject_entity_id: str
    object_entity_id: str
    relation_type: str
    posterior: float
    uncertainty: float


@dataclass(frozen=True)
class EventHypothesis(NestedRecord):
    event_id: str
    type: str
    participants: tuple[str, ...]
    start_epoch: int
    end_epoch: int
    support_refs: tuple[str, ...]
    posterior: float
    uncertainty: float


@dataclass(frozen=True)
class PosteriorMode(NestedRecord):
    state: str
    mass: float


@dataclass(frozen=True)
class Provenance(NestedRecord):
    observation_ids: tuple[str, ...]
    factor_ids: tuple[str, ...]
    acquisition_ids: tuple[str, ...]
    checkpoint_id: str | None
    provenance_group: str | None
    trusted_provenance: bool
    unknown_fields: tuple[str, ...]


@dataclass(frozen=True)
class PredictedState(NestedRecord):
    entity_id: str
    mean: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class PredictionUncertainty(NestedRecord):
    source: str
    value: float | None


@dataclass(frozen=True)
class DependenceSensitivity(NestedRecord):
    decision_invariance: str
    authoritative_single_posterior: bool
    posterior_range: Mapping[str, float]


@dataclass(frozen=True)
class DecisionBudget(NestedRecord):
    computations_used: int
    requests_used: int
    exhausted: bool


# ---------------------------------------------------------------------------
# Canonical records (one per JSON Schema)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ObservationRecord(Contract):
    schema_title: ClassVar[str] = "ObservationRecord"

    observation_id: str
    ingestion_id: str
    schema_version: str
    payload_sha256: str
    content_sha256: str
    acquisition_id: str | None
    capture_start_ns: int
    capture_end_ns: int
    source: str
    sensor_id: str | None
    session_id: str | None
    modality: str
    camera: Mapping[str, Any] | None
    coordinate_frame: str
    quality: Mapping[str, Any] | None
    reliability: Mapping[str, Any]
    provenance_confidence: float
    provenance_group: str | None
    trusted_provenance: bool
    encoder_version: str | None
    relationships: tuple[str, ...]
    unknown_fields: tuple[str, ...]
    task_context: str | None


@dataclass(frozen=True)
class EvidenceFactor(Contract):
    schema_title: ClassVar[str] = "EvidenceFactor"

    factor_id: str
    group_id: str
    schema_version: str
    proposition: str
    scope: Scope
    state_vocabulary: tuple[str, ...]
    log_likelihoods: tuple[float, ...]
    calibration_version: str | None
    quality: EvidenceQuality | None
    reliability: float | None
    informativeness: float | None
    source_observation: str
    acquisition_id: str | None
    dependence_class: str
    neutral: bool
    certificate: FactorCertificate | None
    producer_version: str


@dataclass(frozen=True)
class EvidenceGroup(Contract):
    schema_title: ClassVar[str] = "EvidenceGroup"

    group_id: str
    factor_ids: tuple[str, ...]
    proposition: str
    joint_model: Mapping[str, Any] | None
    dependence: str
    calibration_version: str | None
    version: str
    sensitivity: Mapping[str, Any] | None


@dataclass(frozen=True)
class EntityState(Contract):
    schema_title: ClassVar[str] = "EntityState"

    entity_id: str
    belief_version: int
    birth_epoch: int
    existence_probability: float
    identity_alternatives: tuple[IdentityAlternative, ...]
    category_distribution: Mapping[str, float]
    attributes: Mapping[str, Any]
    spatial_state: SpatialState
    visibility: str
    temporal_history_ref: str | None
    provenance_refs: tuple[str, ...]
    uncertainty: Uncertainty


@dataclass(frozen=True)
class AssociationBelief(Contract):
    schema_title: ClassVar[str] = "AssociationBelief"

    belief_version: int
    epoch: int
    hypotheses: tuple[AssignmentHypothesis, ...]
    inference_status: AssociationStatus
    tail_bound: float | None


@dataclass(frozen=True)
class LagBoundaryCheckpoint(Contract):
    schema_title: ClassVar[str] = "LagBoundaryCheckpoint"

    checkpoint_id: str
    epoch: int
    created_at_ns: int
    particles: ParticlesRef
    discrete: FileRef
    continuous: FileRef
    categorical: FileRef
    open_groups: FileRef
    ancestry_ids: FileRef
    model_versions: ModelVersions
    schema_version: str
    parent_checkpoint_id: str | None
    content_sha256: str


@dataclass(frozen=True)
class ConflictRecord(Contract):
    schema_title: ClassVar[str] = "ConflictRecord"

    conflict_id: str
    proposition: str
    scope: Scope
    factor_ids: tuple[str, ...]
    conflict_type: str
    severity: float
    retained: bool
    posterior_modes: tuple[PosteriorMode, ...]
    resolution: str
    version: str
    resolution_refs: tuple[str, ...] = ()


@dataclass(frozen=True)
class BeliefSnapshot(Contract):
    schema_title: ClassVar[str] = "BeliefSnapshot"

    belief_version: int
    epoch: int
    timestamp: Timestamp
    filter: FilterState
    smoothed: SmoothedState | None
    boundary: LagBoundaryCheckpoint | None
    lag: LagWindow
    entities: tuple[EntityState, ...]
    scene_relations: tuple[SceneRelation, ...]
    events: tuple[EventHypothesis, ...]
    conflicts: tuple[ConflictRecord, ...]
    uncertainty: Uncertainty
    inference_status: BeliefInferenceStatus
    provenance: Provenance


@dataclass(frozen=True)
class StatePrediction(Contract):
    schema_title: ClassVar[str] = "StatePrediction"

    prediction_id: str
    belief_version: int
    horizon: int
    horizon_seconds: float
    prediction_type: str
    predicted: tuple[PredictedState, ...]
    uncertainty: PredictionUncertainty
    model_version: str
    extrapolation: bool = False


@dataclass(frozen=True)
class Decision(Contract):
    schema_title: ClassVar[str] = "Decision"

    decision_id: str
    task: str
    choice: str | None
    posterior: Mapping[str, float]
    expected_loss: float
    calibration_version: str | None
    belief_version: int
    conflict_ids: tuple[str, ...]
    evidence_sufficiency: str
    inference_status: str
    dependence_sensitivity: DependenceSensitivity | None
    budget: DecisionBudget
    abstained: bool
    abstention_reason: str | None
    escalation: str | None
    limitations: tuple[str, ...]


@dataclass(frozen=True)
class AuditEntry(Contract):
    schema_title: ClassVar[str] = "AuditEntry"

    audit_id: str
    sequence: int
    timestamp_ns: int
    episode_id: str
    entry_type: str
    belief_version: int | None
    payload: Mapping[str, Any]
    prev_hash: str | None
    hash: str


RECORD_CLASSES = {
    "ObservationRecord": ObservationRecord,
    "EvidenceFactor": EvidenceFactor,
    "EvidenceGroup": EvidenceGroup,
    "EntityState": EntityState,
    "AssociationBelief": AssociationBelief,
    "BeliefSnapshot": BeliefSnapshot,
    "LagBoundaryCheckpoint": LagBoundaryCheckpoint,
    "ConflictRecord": ConflictRecord,
    "StatePrediction": StatePrediction,
    "Decision": Decision,
    "AuditEntry": AuditEntry,
}


__all__ = [
    "AssignmentHypothesis",
    "AssignmentProjection",
    "AssociationBelief",
    "AssociationStatus",
    "AuditEntry",
    "BeliefInferenceStatus",
    "BeliefSnapshot",
    "Budget",
    "ConflictRecord",
    "Decision",
    "DecisionBudget",
    "DependenceSensitivity",
    "EntityState",
    "EventHypothesis",
    "EvidenceFactor",
    "EvidenceGroup",
    "EvidenceQuality",
    "FactorCertificate",
    "FileRef",
    "FilterState",
    "IdentityAlternative",
    "LagBoundaryCheckpoint",
    "LagWindow",
    "ModelVersions",
    "ObservationRecord",
    "ParticlesRef",
    "PosteriorMode",
    "PredictedState",
    "PredictionUncertainty",
    "Provenance",
    "RECORD_CLASSES",
    "SceneRelation",
    "Scope",
    "SmoothedState",
    "SpatialState",
    "StatePrediction",
    "Timestamp",
    "Uncertainty",
]
