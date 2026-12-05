"""Frozen schema identities for RHAN-ATLAS Wave 0."""

SCHEMA_FILES = [
    "observation_record.schema.json",
    "evidence_factor.schema.json",
    "evidence_group.schema.json",
    "entity_state.schema.json",
    "association_belief.schema.json",
    "belief_snapshot.schema.json",
    "lag_boundary_checkpoint.schema.json",
    "conflict_record.schema.json",
    "state_prediction.schema.json",
    "decision.schema.json",
    "audit_entry.schema.json",
]

SCHEMA_TITLES = [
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
]

SCHEMA_IDS = {
    "observation_record": "https://rhan.local/schemas/observation_record.schema.json",
    "evidence_factor": "https://rhan.local/schemas/evidence_factor.schema.json",
    "evidence_group": "https://rhan.local/schemas/evidence_group.schema.json",
    "entity_state": "https://rhan.local/schemas/entity_state.schema.json",
    "association_belief": "https://rhan.local/schemas/association_belief.schema.json",
    "belief_snapshot": "https://rhan.local/schemas/belief_snapshot.schema.json",
    "lag_boundary_checkpoint": "https://rhan.local/schemas/lag_boundary_checkpoint.schema.json",
    "conflict_record": "https://rhan.local/schemas/conflict_record.schema.json",
    "state_prediction": "https://rhan.local/schemas/state_prediction.schema.json",
    "decision": "https://rhan.local/schemas/decision.schema.json",
    "audit_entry": "https://rhan.local/schemas/audit_entry.schema.json",
}

SCHEMA_IDS_BY_TITLE = {
    "ObservationRecord": SCHEMA_IDS["observation_record"],
    "EvidenceFactor": SCHEMA_IDS["evidence_factor"],
    "EvidenceGroup": SCHEMA_IDS["evidence_group"],
    "EntityState": SCHEMA_IDS["entity_state"],
    "AssociationBelief": SCHEMA_IDS["association_belief"],
    "BeliefSnapshot": SCHEMA_IDS["belief_snapshot"],
    "LagBoundaryCheckpoint": SCHEMA_IDS["lag_boundary_checkpoint"],
    "ConflictRecord": SCHEMA_IDS["conflict_record"],
    "StatePrediction": SCHEMA_IDS["state_prediction"],
    "Decision": SCHEMA_IDS["decision"],
    "AuditEntry": SCHEMA_IDS["audit_entry"],
}