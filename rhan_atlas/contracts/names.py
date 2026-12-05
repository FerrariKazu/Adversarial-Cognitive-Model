"""Frozen subsystem and contract names for RHAN-ATLAS Wave 0."""

SUBSYSTEMS = [
    ("SS1", "Sensor & modality encoders"),
    ("SS2", "Observation manager"),
    ("SS3", "Entity association"),
    ("SS4", "Evidence-factor compiler"),
    ("SS5", "Dependence engine"),
    ("SS6", "Reliability & uncertainty"),
    ("SS7", "Belief engine"),
    ("SS8", "World model"),
    ("SS9", "Active perception"),
    ("SS10", "Adaptive computation"),
    ("SS11", "Decision system"),
    ("SS12", "Memory"),
    ("SS13", "Audit"),
]

SUBSYSTEM_IDS = [item[0] for item in SUBSYSTEMS]
SUBSYSTEM_NAMES = [item[1] for item in SUBSYSTEMS]

CONTRACT_NAMES = [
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

INTERFACE_NAMES = SUBSYSTEM_IDS + CONTRACT_NAMES