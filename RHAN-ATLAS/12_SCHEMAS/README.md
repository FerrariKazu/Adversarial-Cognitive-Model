# Schemas

**Status:** NORMATIVE · **Version:** 1.0

Eleven machine-readable JSON Schemas cover the records that cross the most
important ownership boundaries. Other contracts are specified in prose in the
named documents; they are converted to schemas when their wave begins.

| Schema | Contract | Detailed document |
|---|---|---|
| `observation_record.schema.json` | `ObservationRecord` | `04_.../OBSERVATION_SCHEMA.md` |
| `evidence_factor.schema.json` | `EvidenceFactor` | `04_.../EVIDENCE_FACTOR_MODEL.md` |
| `evidence_group.schema.json` | `EvidenceGroup` | `04_.../DEPENDENCE_MODEL.md` |
| `entity_state.schema.json` | `EntityState` | `02_.../CANONICAL_WORLD_STATE.md` |
| `association_belief.schema.json` | `AssociationBelief` | `05_.../ASSOCIATION_ENUMERATION.md` |
| `belief_snapshot.schema.json` | `BeliefSnapshot` | `06_.../BELIEF_STATE.md` |
| `lag_boundary_checkpoint.schema.json` | `LagBoundaryCheckpoint` | `05_.../BOUNDARY_CHECKPOINT.md` |
| `conflict_record.schema.json` | `ConflictRecord` | `04_.../CONFLICT_MODEL.md` |
| `state_prediction.schema.json` | `StatePrediction` | `06_.../PREDICTIVE_WORLD_MODEL.md` |
| `decision.schema.json` | `Decision` | `07_.../DECISION_AND_ABSTENTION.md` |
| `audit_entry.schema.json` | `AuditEntry` | `13_.../AUDIT_ARCHITECTURE.md` |

## Prose-only contracts (schema at wave start)

`CanonicalObservation` (`OBSERVATION_SCHEMA.md`), `VisualMeasurement`/`Detection`
(`IMAGE_TO_FACTOR_PIPELINE.md`), `EntityHypothesis` (`CANONICAL_WORLD_STATE.md`),
`AssignmentHypothesis` (`ASSOCIATION_ENUMERATION.md`), `EvidencePacket`
(`EVIDENCE_FACTOR_MODEL.md`), `DependenceRecord` (`DEPENDENCE_MODEL.md`),
`ReliabilityEstimate` (`RELIABILITY_AND_QUALITY.md`), `UncertaintyRecord`
(`UNCERTAINTY_PROPAGATION.md`), `BeliefParticle` (`PARTICLE_MODEL.md`),
`Intervention`/`CounterfactualQuery` (`08_CAUSAL_REASONING/`),
`AcquisitionProposal` (`ACTIVE_PERCEPTION.md`), `ComputationProposal`
(`ADAPTIVE_COMPUTATION.md`), `ModelArtifact`/`DatasetManifest`
(`10_TRAINING/`).

## Validation

Validation uses `jsonschema` 4.x with `Draft202012Validator` and an explicit
`FormatChecker`. Run:

```
/tmp/rhan_verify_venv/bin/python 14_VALIDATION/harness/validate_schemas.py
```

All 11 schemas, their relative `$ref`s, and 22 positive/negative fixtures passed
in the Wave 0.1 closure pass.
