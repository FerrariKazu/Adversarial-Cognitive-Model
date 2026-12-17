# 20 — System Interfaces and Data Schemas

Schemas are **conceptual and machine-readable** (YAML-style type notation). They are integration contracts, not implementation code. Conventions:

* `T?` optional; `Known<T>` / `Unknown` / `Assumed<T>` is the tri-state wrapper (file 05); `Dist<T>` a distribution descriptor `{family, params, support}`; `Ref<X>` an immutable id pointer.
* Every message has `schema_version`, `trace_id`, `epoch_id`, `component_version`, `config_hash`.
* Breaking changes bump the major `schema_version`; consumers must reject unknown majors.

## 1. Data-flow overview

```mermaid
flowchart LR
  ENC -- "ETI" --> EAE
  OBM -- "OR" --> ENC
  OBM -- "OR" --> EAE
  OBM -- "OR + metadata relations" --> ERP
  EAE -- "AssociationResult" --> ERP
  EAE -- "AssociationResult" --> ELA
  ERP -- "RelationGraph" --> ELA
  ELA -- "EvidencePosterior" --> BSM
  BSM -- "BeliefState" --> PWM
  PWM -- "WorldPrediction + Surprise" --> BSM
  PWM -- "PredictedState" --> EAE
  BSM -- "BeliefSummary" --> VCC
  BSM -- "BeliefState + Sufficiency" --> DAG
  VCC -- "AcquisitionPlan / ComputePlan" --> OBM
  VCC -- "ComputePlan" --> ENC
  DAG -- "Decision" --> OUT["External"]
  OBM -- "MemoryWrite" --> MAS
  BSM -- "MemoryWrite" --> MAS
  MAS -- "MemoryQueryResult" --> EAE
  MAS -- "MemoryQueryResult" --> ELA
  MAS -- "MemoryQueryResult" --> BSM
```

## 2. Common types

```yaml
Envelope:
  schema_version: semver
  trace_id: uuid
  epoch_id: int
  component: enum[ENC,OBM,EAE,ERP,ELA,BSM,PWM,VCC,DAG,MAS]
  component_version: string
  config_hash: sha256
  created_at: timestamp

Tristate<T>:
  state: enum[KNOWN, UNKNOWN, ASSUMED]
  value: T?                        # present iff KNOWN or ASSUMED
  verification: enum[ATTESTED, VERIFIED, DERIVED, SELF_REPORTED]?   # KNOWN only
  provenance_confidence: float[0,1]?                               # undefined when UNKNOWN
  assumption_id: string?                                           # ASSUMED only

EpistemicStatus: enum[OBSERVED, INFERRED, PREDICTED, HYPOTHETICAL]

Dist<T>:
  family: enum[CATEGORICAL, DIRICHLET, GAUSSIAN, MATRIX_FISHER, BETA, PARTICLES, MIXTURE]
  params: map
  n_samples: int?
```

## 3. Visual (and other) encoders — ENC

```yaml
EncoderInput:
  or_id: Ref<ObservationRecord>
  modality: enum[RGB, VIDEO_CLIP, DEPTH, POSE, AUDIO, TEXT, SENSOR]
  payload_ref: uri
  compute_tier: enum[T1,T2,T3]
  crop: {entity_id?, bbox?, resolution?}?

ETI:
  or_id: Ref<ObservationRecord>
  modality: string
  tokens: tensor[N, 384]
  positions: tensor[N, 64]
  sigma: tensor[N, 16]               # aleatoric
  epistemic_var: tensor[N]           # ensemble
  global_token: tensor[384]
  encoder_version: string
  adapter_set: string
  time_offsets: tensor[N]?
```

## 4. Observation Manager — OBM

```yaml
RawIngest:
  payload: bytes_or_uri
  declared_metadata: map
  credentials: object?

ObservationRecord:
  or_id: uuid7
  content_hash: sha256
  raw_ref: uri
  ingest_time: timestamp
  capture_time: Tristate<timestamp>
  capture_time_sigma: float?
  source_id: Tristate<string>
  sensor_id: Tristate<string>
  capture_session_id: Tristate<string>
  modality: enum
  camera: {intrinsics: Tristate<mat3>, extrinsics: Tristate<se3>, pose_cov: Tristate<mat6>, distortion: Tristate<vec>}?
  spatial_meta: map<string, Tristate<any>>
  acquisition_context: enum[USER, SCHEDULED, RHAN_REQUESTED, PLATFORM, DATASET, UNKNOWN]
  quality_estimate: {values: vec4, cov: mat4, estimator_version: string}?
  known_reliability: {verdict: enum[VERIFIED_TRUSTED, VERIFIED_UNTRUSTED, UNKNOWN, SELF_REPORTED_TRUSTED, SELF_REPORTED_UNTRUSTED],
                      verification: enum, scope: object, gate_certificate: Ref<GateCertificate>?}
  transform_history: list<{op: string, params: map, verified: bool}>
  relations: list<Ref<Relation>>
  status: enum[ACCEPTED, REJECTED, QUARANTINED, RETRACTED]
  multiplicity: int
  canonical_or_id: Ref<ObservationRecord>?       # set for exact duplicates

DuplicateNotice: {or_id, canonical_or_id, hash, multiplicity}
ValidationReport: {or_id, checks: list<{name, pass, detail}>, inconsistent_fields: list<string>}
Retraction: {target: enum[OR, TRUST_VERDICT, RELATION, ASSUMPTION], target_id, reason, actor, time}
```

## 5. Entity Association — EAE

```yaml
AssociationInput:
  epoch_id: int
  ors: list<Ref<ObservationRecord>>
  eti: list<ETI>
  entity_table: EntityTable              # predicted: t|t-1
  cameras: list<Camera>
  tier: enum

EntityTable:
  entities: list<Entity>
Entity:
  entity_id: uuid
  existence: Dist<BETA>
  identity_descriptor: tensor[128]
  appearance_memory_ref: Ref<AppearanceMemory>
  geometry: {position: Dist<GAUSSIAN>, orientation: Dist<MATRIX_FISHER>, extent: Dist<GAUSSIAN>}
  state: {h: tensor[256], z: Dist<GAUSSIAN>[64]}
  lifecycle: enum[CANDIDATE, ACTIVE, OCCLUDED, LOST, MERGED, SPLIT]
  identity_hypotheses: list<{hypothesis_id, kind: enum[MERGE,SPLIT,NEW], posterior: float}>
  order_semantics: enum[EXCHANGEABLE, ORDERED]

AssociationResult:
  proposals: list<{proposal_id, or_id, slot: tensor[256], mask_ref, box2d, box3d?, visibility: float}>
  assignment: tensor[P, K+2]             # posterior over entities, NEW, BG
  assignment_samples: tensor[S_A, P]     # Gumbel-Sinkhorn draws
  new_entities: list<Entity>
  identity_questions: list<Question>
  flags: list<enum[APPEARANCE_ONLY, IDENTITY_UNCERTAIN, NO_ENTITY]>
```

## 6. Evidence Relationship Processor — ERP

```yaml
RelationRequest: {ors, eti, association: AssociationResult, provenance_memory: MemoryQueryResult, tier}

Relation:
  relation_id: uuid
  type: enum[EXACT_IDENTITY, KNOWN_TRANSFORM, ACQUISITION, SHARED_SOURCE, DEPENDENCE, OVERLAP, COMPLEMENTARITY, VISUAL_SIMILARITY]
  mode: enum[DETERMINISTIC, METADATA, LEARNED, PROBABILISTIC, DIAGNOSTIC]
  members: list<Ref<ObservationRecord>>         # >2 for hyperedges
  status: enum[UNKNOWN, ESTIMATED, KNOWN, CORROBORATED, VERIFIED, REFUTED]
  value: {probability?: float, strength?: float, ci: [float,float]?}
  provenance_confidence: float?
  basis: {fields_used: list<string>, estimator_version?: string, teacher_relative: bool}

RelationGraph:
  items: list<Ref<ObservationRecord>>            # canonical only
  relations: list<Relation>
  partition_samples: list<list<int>>             # S x n cluster labels
  cluster_strength: list<{cluster_id, acquisition_type, rho: Dist<BETA>}>
  gate_certificates: list<GateCertificate>
  sensitivity: {phi: float, decision_flip_fraction: float}

GateCertificate:
  cert_id: uuid
  or_id: Ref<ObservationRecord>
  preconditions: {P1_verified: bool, P2_independence: enum[DECLARED, TESTED, NOT_CERTIFIED], P3_scope: bool, P4_non_adversarial: bool}
  applied: bool
```

## 7. Evidence Aggregator — ELA

```yaml
EvidenceItem:
  ei_id: uuid
  or_id: Ref<ObservationRecord>
  entity_id: Ref<Entity>
  association_weight: float
  proposition_id: Ref<Proposition>
  ell_plus: tensor[|Y|]                  # supporting log-evidence
  ell_minus: tensor[|Y|]                 # opposing log-evidence
  regime_posterior: {R: float, D: float, M: float, U: float}
  reliability: {quality: vec4, informativeness: float, trust: float, trust_ci: [float,float]}
  uncertainty: {aleatoric: float, epistemic: float}
  version: int

EvidencePosterior:
  proposition_id: Ref<Proposition>
  p_bar: tensor[|Y|]
  per_sample: tensor[N_MC, |Y|]?
  n_eff: float
  n_clusters: int
  complementarity_terms: list<{hyperedge: Ref<Relation>, contribution: tensor}>
  flags: list<enum[SINGLE_CLUSTER_DOMINANCE, OVERLAP_DEPENDENCE_MISMATCH, GATE_PRECONDITION_NOT_CERTIFIED, RELATION_SENSITIVE]>
  accounting: EvidenceAccounting

EvidenceAccounting:
  leave_one_out: list<{ei_id, kl, margin_delta}>
  leave_cluster_out: list<{cluster_id, kl, margin_delta}>
  shapley: list<{cluster_id, value, method: enum[EXACT, MC]}>?
  support: list<Ref<EvidenceItem>>
  oppose: list<Ref<EvidenceItem>>
```

## 8. Belief-State Manager — BSM

```yaml
Proposition:
  proposition_id: uuid
  entity_id: Ref<Entity>?
  predicate: string
  value: Dist<any>
  status: EpistemicStatus
  lifecycle: enum[UNASSESSED, TENTATIVE, SUPPORTED, CONTESTED, BRANCHED, REVISED, STALE, RETRACTED]
  support_set: list<Ref<EvidenceItem>>
  oppose_set: list<Ref<EvidenceItem>>
  branches: list<{branch_id, weight, value: Dist<any>}>
  margin: float
  n_eff: float
  conflict_mass: float
  uncertainty: UncertaintyReport
  last_changed_by: Ref<RevisionRecord>
  version: int

UncertaintyReport: {aleatoric, identity, relation, epistemic, predictive, total, n_mc, calibrated: bool, calibrator_version}

BeliefState:
  epoch_id: int
  entities: list<Entity>
  scene_relations: list<{a: entity_id, b: entity_id, predicate, belief: Dist<BETA>, evidence: list<Ref<EvidenceItem>>}>
  propositions: list<Proposition>
  conflicts: list<ConflictRecord>
  questions: list<Question>
  assumptions: list<{assumption_id, description, consumers: list<string>, prior}>
  ledger_refs: list<Ref<EvidenceItem>>

ConflictRecord:   # see file 10 §4
Question: {question_id, proposition_id, reason: enum[LOW_EVIDENCE, CONFLICT, IDENTITY_UNRESOLVED, RELATION_UNRESOLVED, PROVENANCE_UNKNOWN, PREDICTION_SURPRISE], decision_relevance: float, status}

RevisionRecord:
  revision_id: uuid
  epoch_id: int
  cause: {items: list<Ref<EvidenceItem>>, clusters: list<int>, prediction_surprise?: float, retraction?: Ref<Retraction>}
  changed: list<{proposition_id, before: Dist<any>, after: Dist<any>, operation: enum[STRENGTHEN, WEAKEN, PRESERVE, REVISE, SPAWN, BRANCH, PRUNE, RETRACT]}>
  preserved_certificates: list<{proposition_id, reason: enum[NULL_EVIDENCE, DUPLICATE, GATED]}>
```

## 9. Predictive World Model — PWM

```yaml
WorldStateRequest: {belief: BeliefState, action: Action?, horizon: int, particles: int, tier}
Action: {kind: enum[NONE, CAMERA_MOVE, PLATFORM, INTERVENTION], params: map}

WorldPrediction:
  prediction_id: uuid
  made_at: epoch_id
  target_time: timestamp
  horizon: int
  cells: list<{entity_id, cell, distribution: Dist<any>, status: EpistemicStatus, coverage_calibrated: bool}>
  events: list<{event_type, entities, interval, probability}>
  model_version: string
  ensemble_size: int

Surprise: {entity_id, z_score: float, calibrated: bool, candidates: list<enum[RELIABILITY, ASSOCIATION, CHANGE_POINT]>}
DynamicsClass: {entity_id, p_static: float}
CounterfactualQuery: {factual_epoch, intervention: Intervention, outcome_cells: list<string>}
CounterfactualAnswer: {status: EpistemicStatus(HYPOTHETICAL), identifiability: enum[UNIDENTIFIED, ASSUMED_L1, IDENTIFIED_WITHIN_SUPPORT, IDENTIFIED_MODEL],
                       difference: Dist<any>, assumptions: list<string>, ledger_dependencies: list<Ref<EvidenceItem>>}
```

## 10. Active perception and compute — VCC

```yaml
VCCInput: {belief_summary, questions, utility_spec, channel_spec, budget, risk_profile, cost_table}
AcquisitionPlan:
  action: {type: enum[VIEW,REGION,MODALITY,ASK_USER,PROVENANCE,WAIT,MOVE,SELECT_CAMERA,SENSOR_TASK,ENV_ACTION], params: map}
  voi: {total: float, gain: float, cost: float, risk: float}
  target_question: Ref<Question>
  mc_samples: int
  simulator_version: string
  safety_cleared: bool
ComputePlan: {tier_per_component: map<string, enum[T0,T1,T2,T3]>, expected_gain: float, price_mu: float, reason_codes: list<string>}
StoppingCertificate: {reason: enum[SUFFICIENT, VOI_NONPOSITIVE, BUDGET_STOP, NO_CHANNEL], margin_lb: float, conflict_open: bool, voi_max: float, budget_remaining: map}
```

## 11. Decision system — DAG

```yaml
DecisionInput: {belief: BeliefState, calibrated_posteriors: map, sufficiency: SufficiencyVector, utility_spec, risk_profile, safety_clearance?}
SufficiencyVector: {n_eff: Check, n_clusters: Check, coverage: Check, conflict: Check, dominance: Check, provenance: Check, relation_sensitivity: Check, epistemic_ood: Check, identity: Check}
Check: {pass: bool, value: float, threshold: float}
Decision:
  type: enum[ANSWER, ACT, REQUEST, ABSTAIN, ESCALATE, PREDICT]
  payload: map
  confidence: float
  sufficiency_report: SufficiencyVector
  evidence_accounting: EvidenceAccounting
  disclosures: list<enum[OPEN_CONFLICT, UNKNOWN_PROVENANCE, BUDGET_LIMITED, ASSUMED_ASSUMPTION]>
  reason_code: enum[INSUFFICIENT_EVIDENCE, UNRESOLVED_CONFLICT, UNKNOWN_PROVENANCE, OUT_OF_DISTRIBUTION, BUDGET_EXHAUSTED, RISK_THRESHOLD, IDENTITY_UNRESOLVED, NO_CHANNEL]?
  conformal_set: list<label>?
  capability_manifest_ref: Ref<CapabilityManifest>
  trace_id: uuid
```

## 12. Memory subsystem — MAS

```yaml
MemoryWrite: {store: enum[EPISODIC, SEMANTIC, WORLD_STATE, PROCEDURAL, PROVENANCE], payload: any, ledger_refs: list<uuid>, status: enum[COMMITTED, PROVISIONAL, QUARANTINED]}
MemoryQuery: {store, key, filters, as_of: epoch?}
MemoryQueryResult: {records: list<any>, retrieval_basis: enum[ID, ENTITY, TIME, SIMILARITY_DIAGNOSTIC, PROVENANCE], dependencies: list<uuid>}
ConsolidationProposal: {proposition_id, criteria_report: {independent_clusters: int, conflict_free: bool, calibrated_confidence: float, audited_precision_ci: [float,float], non_self_requested: bool}, decision: enum[PROMOTE, DEFER, REJECT]}
CascadeRecord: {retraction: Ref<Retraction>, affected: {beliefs: list, semantic: list, provenance: list, predictions: list}, recomputed_at: timestamp}
CapabilityManifest: {components: list<{name, active: bool, claim_level: enum[C0,C1,C2,C3,C4,C5], gate_status: enum[PASS,FAIL,NOT_RUN], validated_domains: list<string>}>}
```

## 13. Contract tests (interface conformance)

* **Schema round-trip** for every message; unknown-major rejection.
* **Tri-state integrity:** no `UNKNOWN` field becomes `KNOWN` without `verification` or `ASSUMED` with `assumption_id`.
* **Epistemic-tag integrity:** PREDICTED/HYPOTHETICAL never present in `EvidenceItem` inputs.
* **Reference integrity:** every `Ref<>` resolves in the append-only store.
* **Idempotence:** replaying a message sequence yields identical derived state (tolerance-bounded for GPU paths).
