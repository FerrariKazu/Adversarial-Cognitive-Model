# Component Contracts

**Status:** NORMATIVE · **Version:** 1.0

Each component exposes typed methods; no component reaches into another's fields.

| Component | Public interface | Returns |
|---|---|---|
| `observation.manager` | `commit(raw, metadata) -> ObservationRecord` | immutable record |
| `observation.canonicalize` | `canonicalize(records) -> CanonicalSet` | representatives + relations |
| `perception.encoder` | `encode(batch) -> VisualMeasurements` | detections/tokens/heads |
| `perception.factors` | `compile(measurement, provenance) -> EvidenceFactor[]` | typed factors |
| `association.propose` | `propose(particle, detections) -> AssignmentProposal[]` | ranked proposals |
| `inference.enumerate` | `enumerate(matrix, cap, tol) -> EnumerationResult` | assignments + bound |
| `inference.filter` | `step(belief, epoch) -> BeliefSnapshot` | new version |
| `inference.ukf` | `predict/update(m,S,z,R) -> (m,S,loglik)` | state + likelihood |
| `belief.checkpoint` | `write/restore(snapshot) -> Checkpoint` | verified checkpoint |
| `evidence.dependence` | `group(factors, records) -> DependenceRecord[]` | groups + unknown |
| `adaptive.value` | `voi/voc(belief, action) -> ValueEstimate` | value + interval |
| `decision.policy` | `decide(belief, task) -> Decision` | decision/abstain |
| `audit.log` | `append(entry) -> AuditId` | append-only id |
| `audit.replay` | `replay(episode) -> BeliefTrajectory` | reconstructed states |

## Preconditions and postconditions

Every method documents:
- required record versions;
- required belief status;
- whether it may mutate state (only `filter`, `memory`, `audit` may);
- failure exceptions (`SchemaError`, `IncompleteInference`, `BudgetExceeded`,
  `NumericalError`, `UnsupportedCapability`);
- deterministic seed semantics.
