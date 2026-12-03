# Subsystem Registry

**Status:** NORMATIVE · **Version:** 1.0

| ID | Subsystem | Responsibility | Owns state | Learned? | Deterministic? |
|---|---|---|---|---|---|
| SS1 | Sensor & modality encoders | Produce typed measurements from raw observations | Model weights, preprocessing config | Yes | Inference deterministic given weights |
| SS2 | Observation manager | Validate, hash, canonicalize, timestamp, persist | Observation store | No | Yes |
| SS3 | Entity association | Propose detections↔entities, births/deaths | Proposal sets (not posterior) | Partly (detector, association features) | Enumeration deterministic |
| SS4 | Evidence-factor compiler | Map measurements to proposition likelihood factors | Factor ledger | Yes (factor heads) | Arithmetic deterministic |
| SS5 | Dependence engine | Acquisition relations, source groups, unknown dependence | Relationship graph | Partly | Graph ops deterministic |
| SS6 | Reliability & uncertainty | Reliability, quality, measurement/model uncertainty | Reliability records | Yes (calibrated) | Arithmetic deterministic |
| SS7 | Belief engine | FL-RBPF posterior, smoothing, checkpoints | Authoritative belief | No neural core | Stochastic (seeded) |
| SS8 | World model | State transition, event, observation prediction | Predictive caches | Yes | Stochastic (seeded) |
| SS9 | Active perception | Value of a new observation | Proposal log | Yes (policy) | Deterministic given model |
| SS10 | Adaptive computation | Value of reprocessing existing data | Compute ledger | Yes (policy) | Deterministic given model |
| SS11 | Decision system | Task outputs, abstention, escalation | Decision log | Policy calibrated | Deterministic given posterior |
| SS12 | Memory | Episodic/semantic/world/procedural/uncertainty | Memory stores | Retrieval model | Versioned |
| SS13 | Audit | Append-only reconstruction | Audit log | No | Yes |

## Boundary notes

- SS3 may *propose* an assignment; SS7 *weights* it. SS3 never writes existence.
- SS4 may *predict* a likelihood; SS7 applies it once.
- SS6 estimates reliability from valid outcomes or controlled supervision only.
- SS8 predicts; it never writes an observation.
- SS9 and SS10 share a value vocabulary but have separate budgets and records.
