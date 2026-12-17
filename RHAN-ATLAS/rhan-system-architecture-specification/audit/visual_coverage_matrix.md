# Visual Coverage Audit Matrix — RHAN-ATLAS Documentation Portal

**Date:** 2026-11-26  
**Total Documents Indexed:** 157  
**Current Diagrams:** 1 document (2 diagrams)  
**Target:** Meaningful visual coverage for architectural understanding

---

## Document Classification by Category

| Category | Dir | Docs | Authority | Total Words | Docs with Diagrams | Priority |
|----------|-----|------|-----------|-------------|-------------------|----------|
| ROOT | — | 5 | L0_ROOT | 6,827 | 0 | High |
| 00_PROJECT_CHARTER | 00 | 9 | L1_SPEC | 8,329 | 1 (doc 05) | High |
| 01_REPOSITORY_AUDIT | 01 | 5 | L0_ROOT | 1,508 | 0 | Low |
| 02_SYSTEM_ARCHITECTURE | 02 | 6 | L0_ROOT | 1,542 | 0 | **Critical** |
| 03_PERCEPTION | 03 | 6 | L0_ROOT | 1,509 | 0 | **Critical** |
| 04_OBSERVATION_AND_EVIDENCE | 04 | 7 | L0_ROOT | 2,375 | 0 | **Critical** |
| 05_PROBABILISTIC_INFERENCE | 05 | 14 | L0_ROOT | 9,147 | 0 | **Critical** |
| 06_BELIEF_AND_WORLD_MODEL | 06 | 6 | L0_ROOT | 1,224 | 0 | **Critical** |
| 07_ADAPTIVE_INTELLIGENCE | 07 | 5 | L0_ROOT | 748 | 0 | High |
| 08_CAUSAL_REASONING | 08 | 4 | L0_ROOT | 545 | 0 | Medium |
| 09_MEMORY | 09 | 5 | L0_ROOT | 610 | 0 | Medium |
| 10_TRAINING | 10 | 10 | L0_ROOT | 2,791 | 0 | Medium |
| 11_SOFTWARE_ENGINEERING | 11 | 7 | L0_ROOT | 1,761 | 0 | Low |
| 12_SCHEMAS | 12 | 1 | L0_ROOT | 193 | 0 | Low |
| 13_AUDIT_AND_REPRODUCIBILITY | 13 | 4 | L0_ROOT | 740 | 0 | Low |
| 14_VALIDATION | 14 | 14 | L0_ROOT | 9,047 | 0 | Medium |
| 15_IMPLEMENTATION_ROADMAP | 15 | 12 | L0_ROOT | 1,625 | 0 | Medium |
| 16_ARCHITECTURE_DECISIONS | 16 | 16 | L2_ADR | 4,245 | 0 | Low |
| 17_RESEARCH_TRACEABILITY | 17 | 10 | L3_RESEARCH | 2,108 | 0 | Low |
| 18_REFERENCE_EXAMPLES | 18 | 5 | L3_RESEARCH | 1,259 | 0 | Low |
| 19_LIMITATIONS_AND_DEFERRED_CAPABILITIES | 19 | 4 | L3_RESEARCH | 779 | 0 | Low |

---

## Detailed Visual Coverage Matrix

### 02_SYSTEM_ARCHITECTURE (6 docs) — **CRITICAL PRIORITY**

| Doc | Title | Subject | Recommended Visual | Concept Explained | Source Refs | Producible Now? | Missing Info |
|-----|-------|---------|-------------------|-------------------|-------------|-----------------|--------------|
| 19 | Canonical World State | World state structure | Component table + architecture diagram | Complete world state representation (entities, tracks, identity, dependencies) | 02_SYSTEM_ARCHITECTURE/CANONICAL_WORLD_STATE.md | Yes | None |
| 20 | Executive Architecture | Top-level architecture | Architecture diagram (subsystem relationships) | 16 ambitions mapping to subsystems, data flows | 02_SYSTEM_ARCHITECTURE/EXECUTIVE_ARCHITECTURE.md | Yes | None |
| 21 | Information Flow | Data flow | Sequence diagram + data-flow diagram | End-to-end information flow perception→evidence→inference→belief→decision | 02_SYSTEM_ARCHITECTURE/INFORMATION_FLOW.md | Yes | None |
| 22 | Runtime Profiles | Execution profiles | State-transition diagram + table | Compute/sensing budgets, operating modes | 02_SYSTEM_ARCHITECTURE/RUNTIME_PROFILES.md | Yes | None |
| 23 | Subsystem Registry | Subsystem catalog | Component table | All subsystems with responsibilities, interfaces | 02_SYSTEM_ARCHITECTURE/SUBSYSTEM_REGISTRY.md | Yes | None |
| 24 | System Contract | Normative contract | Table + constraint diagram | Formal contracts between subsystems | 02_SYSTEM_ARCHITECTURE/SYSTEM_CONTRACT.md | Yes | None |

### 03_PERCEPTION (6 docs) — **CRITICAL PRIORITY**

| Doc | Title | Subject | Recommended Visual | Concept Explained | Source Refs | Producible Now? | Missing Info |
|-----|-------|---------|-------------------|-------------------|-------------|-----------------|--------------|
| 25 | Entity Association | Association logic | Architecture diagram + sequence diagram | Joint assignment model, multi-camera association | 03_PERCEPTION/ENTITY_ASSOCIATION.md | Yes | None |
| 26 | Geometry and Motion | Geometric models | Mathematical visualization + component table | 8-D image-plane state, motion models, coordinate frames | 03_PERCEPTION/GEOMETRY_AND_MOTION.md | Yes | None |
| 27 | Image-to-Factor Pipeline | Perception pipeline | Data-flow diagram + component table | Encoder → detection → measurements → factors | 03_PERCEPTION/IMAGE_TO_FACTOR_PIPELINE.md | **Partially** (doc 05 has 2 diagrams) | Full encoder detail, calibration flow |
| 28 | Multimodal Architecture | Multimodal design | Architecture diagram | Future multimodal fusion (planned) | 03_PERCEPTION/MULTIMODAL_ARCHITECTURE.md | Yes (spec only) | Implementation details |
| 29 | Visual Encoder | Encoder architecture | Component table + architecture diagram | Multi-scale feature extraction, backbone, heads | 03_PERCEPTION/VISUAL_ENCODER.md | Yes | Training specifics |
| 30 | Visual Ontology v1 | Object taxonomy | Hierarchy diagram + table | Class hierarchy, attributes, relationships | 03_PERCEPTION/VISUAL_ONTOLOGY_V1.md | Yes | None |

### 04_OBSERVATION_AND_EVIDENCE (7 docs) — **CRITICAL PRIORITY**

| Doc | Title | Subject | Recommended Visual | Concept Explained | Source Refs | Producible Now? | Missing Info |
|-----|-------|---------|-------------------|-------------------|-------------|-----------------|--------------|
| 31 | Complementarity | Evidence complementarity | Venn diagram + table | Complementary vs redundant evidence | 04_OBSERVATION_AND_EVIDENCE/COMPLEMENTARITY.md | Yes | None |
| 32 | Conflict Model | Conflict handling | State-transition diagram + table | Conflict detection, representation, preservation | 04_OBSERVATION_AND_EVIDENCE/CONFLICT_MODEL.md | Yes | None |
| 33 | Dependence Model | Dependence classification | Graph visualization + table | Dependence types, sensitivity bands, grouping | 04_OBSERVATION_AND_EVIDENCE/DEPENDENCE_MODEL.md | Yes | None |
| 34 | Evidence Factor Model | Factor compilation | Architecture diagram + component table | Factor types, compilation pipeline, calibration | 04_OBSERVATION_AND_EVIDENCE/EVIDENCE_FACTOR_MODEL.md | Yes | None |
| 35 | Observation Schema | Observation structure | Schema diagram + table | Observation record structure, fields, types | 04_OBSERVATION_AND_EVIDENCE/OBSERVATION_SCHEMA.md | Yes | None |
| 36 | Provenance and Duplicates | Provenance tracking | Sequence diagram + state diagram | Duplicate detection, canonicalization, ledger | 04_OBSERVATION_AND_EVIDENCE/PROVENANCE_AND_DUPLICATES.md | Yes | None |
| 37 | Reliability and Quality | Reliability estimation | Component table + mathematical visualization | Reliability variables, quality metrics, estimation | 04_OBSERVATION_AND_EVIDENCE/RELIABILITY_AND_QUALITY.md | Yes | None |

### 05_PROBABILISTIC_INFERENCE (14 docs) — **CRITICAL PRIORITY**

| Doc | Title | Subject | Recommended Visual | Concept Explained | Source Refs | Producible Now? | Missing Info |
|-----|-------|---------|-------------------|-------------------|-------------|-----------------|--------------|
| 38 | Approximation and Failure Semantics | Approximation bounds | Mathematical visualization + table | Approximation guarantees, failure modes | 05_PROBABILISTIC_INFERENCE/APPROXIMATION_AND_FAILURE_SEMANTICS.md | Yes | None |
| 39 | Association Enumeration | Murty k-best / B&B | Architecture diagram + algorithm visualization | Assignment enumeration algorithms | 05_PROBABILISTIC_INFERENCE/ASSOCIATION_ENUMERATION.md | Yes | None |
| 40 | Lag Boundary Checkpoint | Fixed-lag boundary | State-transition diagram | Checkpoint structure, forward filtering only | 05_PROBABILISTIC_INFERENCE/BOUNDARY_CHECKPOINT.md | Yes | None |
| 41 | Branch and Bound | B&B algorithm | Algorithm visualization + tree diagram | Branch-and-bound with residual bounds | 05_PROBABILISTIC_INFERENCE/BRANCH_AND_BOUND.md | Yes | None |
| 42 | Fixed-Lag Smoothing | Smoothing algorithm | Sequence diagram + mathematical visualization | Fixed-lag smoothing within FL-RBPF | 05_PROBABILISTIC_INFERENCE/FIXED_LAG_SMOOTHING.md | Yes | None |
| 43 | FL-RBPF Specification | Core inference engine | Architecture diagram + component table | Complete FL-RBPF specification | 05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md | **Yes** | None |
| 44 | Importance Weighting | Weight computation | Mathematical visualization | Importance weights, ESS, weight degeneracy | 05_PROBABILISTIC_INFERENCE/IMPORTANCE_WEIGHTING.md | Yes | None |
| 45 | Joint Probability Model | Joint distribution | Graphical model diagram + equations | Factor graph, joint probability structure | 05_PROBABILISTIC_INFERENCE/JOINT_PROBABILITY_MODEL.md | Yes | None |
| 46 | Murty Assignment | Murty k-best | Algorithm visualization + example | Murty algorithm for k-best assignments | 05_PROBABILISTIC_INFERENCE/MURTY_ASSIGNMENT.md | Yes | None |
| 47 | Particle Model | Particle representation | Component table + state diagram | Particle structure, continuous + discrete state | 05_PROBABILISTIC_INFERENCE/PARTICLE_MODEL.md | Yes | None |
| 48 | Particle Population and Budgets | Population management | Architecture diagram + table | Budget allocation, population control | 05_PROBABILISTIC_INFERENCE/POPULATION_AND_BUDGETS.md | Yes | None |
| 49 | Resampling and Rejuvenation | Resampling algorithms | Algorithm visualization + state diagram | Systematic resampling, MH rejuvenation | 05_PROBABILISTIC_INFERENCE/RESAMPLING_AND_REJUVENATION.md | Yes | None |
| 50 | Square-Root UKF and Continuous State | UKF architecture | Architecture diagram + mathematical visualization | SR-UKF, sigma points, continuous state estimation | 05_PROBABILISTIC_INFERENCE/UKF_AND_CONTINUOUS_STATE.md | **Yes** | None |
| 51 | ADR — Synthetic G6 Acceptance (`G6-S`) | Validation criteria | Table + acceptance criteria diagram | Synthetic validation gate definition | 05_PROBABILISTIC_INFERENCE/WAVE_02_C3_SYNTHETIC_G6_ADR.md | Yes | None |

### 06_BELIEF_AND_WORLD_MODEL (6 docs) — **CRITICAL PRIORITY**

| Doc | Title | Subject | Recommended Visual | Concept Explained | Source Refs | Producible Now? | Missing Info |
|-----|-------|---------|-------------------|-------------------|-------------|-----------------|--------------|
| 52 | Belief Revision | Belief update | Sequence diagram + state diagram | Belief revision, replay, conflict handling | 06_BELIEF_AND_WORLD_MODEL/BELIEF_REVISION.md | Yes | None |
| 53 | Belief State | Belief representation | Component table + architecture diagram | Belief state structure, marginals, hypotheses | 06_BELIEF_AND_WORLD_MODEL/BELIEF_STATE.md | Yes | None |
| 54 | Event Model | Event representation | State diagram + table | Event types, temporal structure | 06_BELIEF_AND_WORLD_MODEL/EVENT_MODEL.md | Yes | None |
| 55 | Predictive World Model | Prediction | Architecture diagram + data-flow | Predictive model, rollout, counterfactual | 06_BELIEF_AND_WORLD_MODEL/PREDICTIVE_WORLD_MODEL.md | Yes | None |
| 56 | Temporal Dynamics | Temporal evolution | State-transition diagram + equations | Temporal dynamics, lag, smoothing | 06_BELIEF_AND_WORLD_MODEL/TEMPORAL_DYNAMICS.md | Yes | None |
| 57 | Uncertainty Propagation | Uncertainty flow | Mathematical visualization + graph | Uncertainty propagation through system | 06_BELIEF_AND_WORLD_MODEL/UNCERTAINTY_PROPAGATION.md | Yes | None |

### 07_ADAPTIVE_INTELLIGENCE (5 docs) — **HIGH PRIORITY**

| Doc | Title | Subject | Recommended Visual | Concept Explained | Source Refs | Producible Now? | Missing Info |
|-----|-------|---------|-------------------|-------------------|-------------|-----------------|--------------|
| 58 | Active Perception | Active sensing | Architecture diagram + decision tree | Sensing actions, VOI, acquisition | 07_ADAPTIVE_INTELLIGENCE/ACTIVE_PERCEPTION.md | Yes | None |
| 59 | Adaptive Computation | Compute adaptation | State diagram + control loop diagram | Compute budget allocation, refinement | 07_ADAPTIVE_INTELLIGENCE/ADAPTIVE_COMPUTATION.md | Yes | None |
| 60 | Computation Control Loop | Control loop | Control loop diagram + sequence | Computation-sensing tradeoff loop | 07_ADAPTIVE_INTELLIGENCE/COMPUTATION_CONTROL_LOOP.md | **Yes** (doc 05 has diagram 2) | Complete loop detail |
| 61 | Decision and Abstention | Decision policy | Decision tree + state diagram | Decision rules, abstention criteria | 07_ADAPTIVE_INTELLIGENCE/DECISION_AND_ABSTENTION.md | Yes | None |
| 62 | Value of Information | VOI computation | Mathematical visualization + graph | VOI for computation and sensing | 07_ADAPTIVE_INTELLIGENCE/VALUE_OF_INFORMATION.md | Yes | None |

### 08_CAUSAL_REASONING (4 docs) — **MEDIUM PRIORITY** (Planned)

| Doc | Title | Subject | Recommended Visual | Concept Explained | Source Refs | Producible Now? | Missing Info |
|-----|-------|---------|-------------------|-------------------|-------------|-----------------|--------------|
| 63 | Causal Validation | Causal validation | Graph diagram + table | Causal graph validation, interventions | 08_CAUSAL_REASONING/CAUSAL_VALIDATION.md | Spec only | Full implementation |
| 64 | Counterfactual Inference | Counterfactuals | Graphical model + sequence | Counterfactual queries, do-calculus | 08_CAUSAL_REASONING/COUNTERFACTUAL_INFERENCE.md | Spec only | Full implementation |
| 65 | Intervention Model | Interventions | Graph diagram + table | Intervention types, effects | 08_CAUSAL_REASONING/INTERVENTION_MODEL.md | Spec only | Full implementation |
| 66 | Structural Model Registry | Structural models | Component table + hierarchy | Structural causal model registry | 08_CAUSAL_REASONING/STRUCTURAL_MODEL_REGISTRY.md | Spec only | Full implementation |

### 09_MEMORY (5 docs) — **MEDIUM PRIORITY**

| Doc | Title | Subject | Recommended Visual | Concept Explained | Source Refs | Producible Now? | Missing Info |
|-----|-------|---------|-------------------|-------------------|-------------|-----------------|--------------|
| 67 | Continual Learning | Continual learning | Architecture diagram + table | CL strategies, replay, regularization | 09_MEMORY/CONTINUAL_LEARNING.md | Spec only | Full implementation |
| 68 | Episodic Memory | Episodic memory | Architecture diagram + data-flow | Episodic storage, retrieval, indexing | 09_MEMORY/EPISODIC_MEMORY.md | Spec only | Full implementation |
| 69 | Procedural Memory | Procedural memory | Architecture diagram | Skill/policy memory | 09_MEMORY/PROCEDURAL_MEMORY.md | Spec only | Full implementation |
| 70 | Semantic Memory | Semantic memory | Knowledge graph diagram | Semantic knowledge representation | 09_MEMORY/SEMANTIC_MEMORY.md | Spec only | Full implementation |
| 71 | World-State Memory | World-state persistence | Architecture diagram + state diagram | World-state checkpointing, recovery | 09_MEMORY/WORLD_STATE_MEMORY.md | Spec only | Full implementation |

### 10_TRAINING (10 docs) — **MEDIUM PRIORITY**

| Doc | Title | Subject | Recommended Visual | Concept Explained | Source Refs | Producible Now? | Missing Info |
|-----|-------|---------|-------------------|-------------------|-------------|-----------------|--------------|
| 72-81 | Training docs | Training pipeline | Component tables + architecture diagrams | Losses, supervision, calibration, architecture | 10_TRAINING/*.md | Spec only | Experimental data |

### 11_SOFTWARE_ENGINEERING (7 docs) — **LOW PRIORITY**

| Doc | Title | Subject | Recommended Visual | Concept Explained | Source Refs | Producible Now? | Missing Info |
|-----|-------|---------|-------------------|-------------------|-------------|-----------------|--------------|
| 82-88 | SE docs | Software contracts | Component tables + architecture | Contracts, config, errors, concurrency | 11_SOFTWARE_ENGINEERING/*.md | Yes | None |

### 12-19 Categories — **LOW PRIORITY**

Schemas, audit, validation, roadmap, ADRs, research traceability, reference examples, limitations — primarily tables, checklists, and structured documentation. Diagrams only where they clarify structure.

---

## Priority Ranking for Visual Development

### Tier 1: Core Architecture (Immediate — Week 1)
1. **Executive Architecture** (doc 20) — 16 ambitions, subsystem relationships
2. **Information Flow** (doc 21) — End-to-end data flow
3. **FL-RBPF Specification** (doc 43) — Core inference engine
4. **Image-to-Factor Pipeline** (doc 27) — Perception pipeline (partial exists)
5. **System Contract** (doc 24) — Normative contracts

### Tier 2: Probabilistic Inference Core (Week 1-2)
6. **Association Enumeration** (doc 39) — Murty + B&B algorithms
7. **Square-Root UKF** (doc 50) — Continuous state estimation
8. **Particle Model** (doc 47) — Particle representation
9. **Importance Weighting** (doc 44) — Weight computation, ESS
10. **Resampling and Rejuvenation** (doc 49) — Resampling algorithms
11. **Fixed-Lag Smoothing** (doc 42) — Smoothing within FL-RBPF
12. **Joint Probability Model** (doc 45) — Factor graph structure

### Tier 3: Evidence & Belief (Week 2)
13. **Evidence Factor Model** (doc 34) — Factor compilation
14. **Dependence Model** (doc 33) — Dependence classification
15. **Conflict Model** (doc 32) — Conflict handling
16. **Belief Revision** (doc 52) — Belief update, replay
17. **Uncertainty Propagation** (doc 57) — Uncertainty flow

### Tier 4: Perception & Adaptive Intelligence (Week 2-3)
18. **Visual Encoder** (doc 29) — Encoder architecture
19. **Entity Association** (doc 25) — Assignment model
20. **Geometry and Motion** (doc 26) — 8-D state, motion models
21. **Computation Control Loop** (doc 60) — Compute/sensing loop
22. **Decision and Abstention** (doc 61) — Decision policy
23. **Value of Information** (doc 62) — VOI computation

### Tier 5: Memory, Causal, Training (Week 3+)
24-33. Memory, Causal, Training subsystems — as implementation progresses

---

## Reusable Visual Components Needed

1. **ComponentTable** — Standardized component tables (Component | Responsibility | Inputs | Outputs | Dependencies)
2. **ArchitectureDiagram** — Subsystem relationship diagrams (Mermaid flowchart)
3. **DataFlowDiagram** — Information flow diagrams (Mermaid flowchart)
4. **SequenceDiagram** — Execution sequences (Mermaid sequenceDiagram)
5. **StateTransitionDiagram** — State machines (Mermaid stateDiagram)
6. **MathVisualization** — Mathematical visualizations (KaTeX + SVG/Canvas)
7. **AlgorithmVisualization** — Algorithm step-through (Mermaid flowchart)
8. **GraphVisualization** — Dependence graphs, factor graphs (Mermaid graph)
9. **DecisionTree** — Decision/abstention trees (Mermaid flowchart)
10. **ExperimentalGraph** — Reusable chart components (Recharts/Chart.js for future data)

---

## Summary Statistics

| Metric | Value |
|--------|-------|
| Total Documents | 157 |
| Documents Needing Diagrams (Critical/High) | 52 |
| Documents Needing Component Tables | 68 |
| Documents Needing Mathematical Visualizations | 28 |
| Documents Needing Algorithm Visualizations | 15 |
| Documents with Existing Diagrams | 1 (2 diagrams) |
| **Coverage Gap** | **99.4%** |

---

## Next Steps

1. **Select FL-RBPF Specification (doc 43)** as quality benchmark subsystem
2. Create component table, architecture diagram, process diagram, mathematical explanations
3. Build reusable visual components during benchmark development
4. Validate quality with technical review
5. Extend to remaining Tier 1-2 subsystems