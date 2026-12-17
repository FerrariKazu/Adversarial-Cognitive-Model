# Prioritized Diagram Plan — RHAN-ATLAS Documentation Portal

**Date:** 2026-11-26  
**Source:** Visual Coverage Audit Matrix (audit/visual_coverage_matrix.md)  
**Goal:** Systematically build visual documentation for all 157 documents, starting with FL-RBPF Specification as quality benchmark

---

## Executive Summary

- **Total Documents:** 157
- **Current Diagrams:** 2 (in doc 05 — Amendment 1.1 verbatim, not RHAN-ATLAS)
- **Critical/High Priority Docs Needing Diagrams:** 52
- **Coverage Gap:** 99.4%

---

## Phase 0: Quality Benchmark Subsystem — FL-RBPF Specification (Doc 43)

**Target:** Complete visual documentation of FL-RBPF as the quality benchmark  
**Timeline:** Week 1  
**Deliverables:**

| # | Visual Component | Type | Source Document | Reusable? |
|---|-----------------|------|-----------------|-----------|
| 1 | FL-RBPF Architecture Diagram | ArchitectureDiagram | 05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md | Yes — core inference engine template |
| 2 | Particle State Component Table | ComponentTable | FL_RBPF_SPECIFICATION.md (Particle Model section) | Yes — standardized table template |
| 3 | Factor Graph Visualization | GraphVisualization | JOINT_PROBABILITY_MODEL.md + FL_RBPF_SPECIFICATION.md | Yes — factor graph template |
| 4 | Fixed-Lag Smoothing Sequence | SequenceDiagram | FIXED_LAG_SMOOTHING.md + FL_RBPF_SPECIFICATION.md | Yes — smoothing template |
| 5 | Importance Weighting Math Visualization | MathVisualization | IMPORTANCE_WEIGHTING.md | Yes — weight/ESS formulas |
| 6 | Resampling Algorithm Flow | AlgorithmVisualization | RESAMPLING_AND_REJUVENATION.md | Yes — resampling template |
| 7 | Population Budget Allocation Table | ComponentTable | POPULATION_AND_BUDGETS.md | Yes — budget table template |
| 8 | Boundary Checkpoint State Machine | StateTransitionDiagram | BOUNDARY_CHECKPOINT.md | Yes — checkpoint template |
| 9 | Murty + B&B Algorithm Visualization | AlgorithmVisualization | MURTY_ASSIGNMENT.md + BRANCH_AND_BOUND.md | Yes — enumeration template |
| 10 | SR-UKF Sigma Point Visualization | MathVisualization | UKF_AND_CONTINUOUS_STATE.md | Yes — UKF template |

**Quality Criteria for Benchmark:**
- All diagrams render correctly in portal (Mermaid + KaTeX)
- Component tables follow standardized schema
- Mathematical visualizations use KaTeX with SVG fallback
- Architecture diagrams use consistent color scheme (subsystem-coded)
- Every visual has traceable source reference to markdown sections
- Cross-references between related diagrams work via anchor links

---

## Phase 1: Tier 1 — Core Architecture (Week 1)

**Priority:** Immediate — enables understanding of entire system

| Rank | Document | Title | Visuals Needed | Dependencies |
|------|----------|-------|----------------|--------------|
| 1 | Doc 20 | Executive Architecture | Architecture diagram (16 ambitions → subsystems), data flow overview | Benchmark components |
| 2 | Doc 21 | Information Flow | End-to-end sequence diagram (perception→evidence→inference→belief→decision), data-flow diagram | Doc 20 |
| 3 | Doc 43 | FL-RBPF Specification | **COMPLETE IN PHASE 0** | — |
| 4 | Doc 27 | Image-to-Factor Pipeline | Data-flow diagram (encoder→detection→measurements→factors), component table | Doc 29 (partial exists) |
| 5 | Doc 24 | System Contract | Normative contract table, constraint diagram | Doc 22, 23 |

**Deliverable:** 5 documents with complete visual coverage, establishing reusable component library

---

## Phase 2: Tier 2 — Probabilistic Inference Core (Week 1-2)

**Priority:** Core inference algorithms — highest technical complexity

| Rank | Document | Title | Visuals Needed | Dependencies |
|------|----------|-------|----------------|--------------|
| 6 | Doc 39 | Association Enumeration | Murty k-best algorithm visualization, B&B tree diagram, partition disjointness | Benchmark (doc 43) |
| 7 | Doc 50 | Square-Root UKF | Sigma point visualization, UKF architecture diagram, continuous state equations | Benchmark |
| 8 | Doc 47 | Particle Model | Particle structure diagram, state diagram (continuous + discrete), component table | Benchmark |
| 9 | Doc 44 | Importance Weighting | Weight computation formulas, ESS visualization, weight degeneracy detection | Benchmark |
| 10 | Doc 49 | Resampling & Rejuvenation | Systematic resampling algorithm, MH rejuvenation flow, state diagram | Benchmark |
| 11 | Doc 42 | Fixed-Lag Smoothing | Smoothing sequence diagram, lag boundary visualization, forward-filter only proof | Benchmark |
| 12 | Doc 45 | Joint Probability Model | Factor graph diagram, joint probability equations, graphical model | Benchmark |

**Deliverable:** 7 documents with complete visual coverage, algorithm visualization library matured

---

## Phase 3: Tier 3 — Evidence & Belief (Week 2)

**Priority:** Evidence compilation and belief management — critical for calibration guarantees

| Rank | Document | Title | Visuals Needed | Dependencies |
|------|----------|-------|----------------|--------------|
| 13 | Doc 34 | Evidence Factor Model | Factor compilation pipeline, factor types table, calibration flow | Tier 1, 2 |
| 14 | Doc 33 | Dependence Model | Dependence graph visualization, sensitivity bands, grouping table | Tier 1 |
| 15 | Doc 32 | Conflict Model | Conflict detection state machine, conflict representation table, preservation flow | Tier 1 |
| 16 | Doc 52 | Belief Revision | Belief update sequence diagram, replay mechanism, conflict handling state diagram | Tier 2 |
| 17 | Doc 57 | Uncertainty Propagation | Uncertainty flow graph, mathematical visualization (covariance propagation), graph diagram | Tier 2 |

**Deliverable:** 5 documents with complete visual coverage, evidence/belief visualization patterns established

---

## Phase 4: Tier 4 — Perception & Adaptive Intelligence (Week 2-3)

**Priority:** Perception pipeline and compute-sensing control

| Rank | Document | Title | Visuals Needed | Dependencies |
|------|----------|-------|----------------|--------------|
| 18 | Doc 29 | Visual Encoder | Multi-scale architecture diagram, component table (backbone, heads, feature pyramid) | Tier 1 |
| 19 | Doc 25 | Entity Association | Joint assignment architecture, multi-camera sequence diagram, component table | Tier 2 |
| 20 | Doc 26 | Geometry and Motion | 8-D state visualization, motion model equations, coordinate frame diagrams | Tier 1 |
| 21 | Doc 60 | Computation Control Loop | Control loop diagram, sequence diagram, budget allocation visualization | Tier 3 |
| 22 | Doc 61 | Decision and Abstention | Decision tree, abstention state diagram, policy visualization | Tier 3 |
| 23 | Doc 62 | Value of Information | VOI computation graph, sensing vs computation tradeoff curves, mathematical visualization | Tier 3 |

**Deliverable:** 6 documents with complete visual coverage, perception/adaptive components reusable

---

## Phase 5: Tier 5 — Memory, Causal, Training (Week 3+)

**Priority:** As implementation progresses — spec-only currently

| Document | Title | Visuals Needed | Status |
|----------|-------|----------------|--------|
| Doc 67-71 | Memory subsystem | Architecture diagrams, data-flow diagrams, state diagrams (5 docs) | Spec only |
| Doc 63-66 | Causal Reasoning | Graph diagrams, intervention tables, structural model registry (4 docs) | Spec only |
| Doc 72-81 | Training | Component tables, architecture diagrams, loss visualizations (10 docs) | Spec only |

**Deliverable:** Visual templates ready; content populated as implementation completes

---

## Reusable Visual Component Library — Build Order

| Order | Component | Implementation | Used By |
|-------|-----------|----------------|---------|
| 1 | **ComponentTable** | React component with standardized schema (Component \| Responsibility \| Inputs \| Outputs \| Dependencies \| Authority) | All 52+ docs |
| 2 | **ArchitectureDiagram** | Mermaid flowchart with subsystem color coding, clickable nodes linking to docs | Tier 1, 4, 5 |
| 3 | **DataFlowDiagram** | Mermaid flowchart with data ports, transformation labels, latency annotations | Tier 1, 3, 4 |
| 4 | **SequenceDiagram** | Mermaid sequenceDiagram with participant lanes, async/sync markers, timing | Tier 1, 2, 3, 4 |
| 5 | **StateTransitionDiagram** | Mermaid stateDiagram-v2 with composite states, history, guards | Tier 2, 3, 4 |
| 6 | **MathVisualization** | KaTeX + SVG renderer with copy-to-LaTeX, responsive scaling | Tier 2, 3, 4 |
| 7 | **AlgorithmVisualization** | Mermaid flowchart with step annotations, complexity badges, decision diamonds | Tier 2, 4 |
| 8 | **GraphVisualization** | Mermaid graph with force-directed option, edge types (dependence, factor, causal) | Tier 2, 3, 5 |
| 9 | **DecisionTree** | Mermaid flowchart with probability annotations, outcome nodes, pruning | Tier 4 |
| 10 | **ExperimentalGraph** | Recharts/Chart.js wrapper for future real-data plots (calibration curves, ESS traces, VOI curves) | Demonstrations page |

---

## Implementation Strategy

### 1. FL-RBPF Benchmark Development (Week 1)
- Create `src/components/visual/` directory structure
- Build ComponentTable, ArchitectureDiagram, MathVisualization first (highest reuse)
- Implement FL-RBPF Specification page with all 10 visuals
- Technical review against source markdown for accuracy

### 2. Component Library Maturation (Week 1-2)
- Extract patterns from benchmark into reusable components
- Add Storybook-style documentation for each visual component
- Establish design system: colors, typography, spacing, interaction patterns
- Cross-reference linking between diagrams and source documents

### 3. Tier Rollout (Week 2-3)
- Apply library to Tier 1-4 documents in priority order
- Each tier validates and extends component library
- Automated checks: diagram render test, link validation, accessibility

### 4. Manifest Integration
- Update MANIFEST.sha256 when diagrams added to markdown source
- Regenerate generated-docs.ts via build script
- Verify in-browser manifest verification still passes

---

## Quality Gates

| Gate | Criteria | Verification |
|------|----------|--------------|
| **Benchmark Pass** | FL-RBPF page renders all 10 visuals correctly; technical review approves accuracy | Manual review + automated render test |
| **Library Stable** | All 10 component types have documented APIs, used in ≥3 docs each | Component usage audit |
| **Tier 1 Complete** | 5/5 Tier 1 docs have complete visual coverage | Checklist |
| **Tier 2 Complete** | 7/7 Tier 2 docs have complete visual coverage | Checklist |
| **Full Portal** | 52/52 Critical/High docs have visual coverage | Audit matrix update |

---

## Resource Requirements

- **Engineering:** 1-2 engineers familiar with React, Mermaid, KaTeX, TypeScript
- **Domain Review:** RHAN architect for technical accuracy on each diagram
- **Tooling:** Mermaid CLI for static validation, KaTeX for math rendering tests
- **Estimated Effort:** 3-4 weeks for Tier 1-4 (52 docs), ongoing for Tier 5

---

## Next Actions

1. ✅ Visual Coverage Audit Matrix complete
2. ✅ Prioritized Diagram Plan complete
3. **NEXT:** Begin Phase 0 — FL-RBPF Specification benchmark development
   - Create visual component directory structure
   - Build ComponentTable component
   - Build ArchitectureDiagram component
   - Build MathVisualization component
   - Implement FL-RBPF Specification page with all visuals

---

## Appendix: Document Number Reference

| Num | Category | Title | Priority |
|-----|----------|-------|----------|
| 19 | 02_SYSTEM_ARCHITECTURE | Canonical World State | Critical |
| 20 | 02_SYSTEM_ARCHITECTURE | Executive Architecture | Critical (Tier 1) |
| 21 | 02_SYSTEM_ARCHITECTURE | Information Flow | Critical (Tier 1) |
| 22 | 02_SYSTEM_ARCHITECTURE | Runtime Profiles | Critical |
| 23 | 02_SYSTEM_ARCHITECTURE | Subsystem Registry | Critical |
| 24 | 02_SYSTEM_ARCHITECTURE | System Contract | Critical (Tier 1) |
| 25 | 03_PERCEPTION | Entity Association | Critical (Tier 4) |
| 26 | 03_PERCEPTION | Geometry and Motion | Critical (Tier 4) |
| 27 | 03_PERCEPTION | Image-to-Factor Pipeline | Critical (Tier 1) |
| 28 | 03_PERCEPTION | Multimodal Architecture | Critical |
| 29 | 03_PERCEPTION | Visual Encoder | Critical (Tier 4) |
| 30 | 03_PERCEPTION | Visual Ontology v1 | Critical |
| 31 | 04_OBSERVATION_AND_EVIDENCE | Complementarity | Critical |
| 32 | 04_OBSERVATION_AND_EVIDENCE | Conflict Model | Critical (Tier 3) |
| 33 | 04_OBSERVATION_AND_EVIDENCE | Dependence Model | Critical (Tier 3) |
| 34 | 04_OBSERVATION_AND_EVIDENCE | Evidence Factor Model | Critical (Tier 3) |
| 35 | 04_OBSERVATION_AND_EVIDENCE | Observation Schema | Critical |
| 36 | 04_OBSERVATION_AND_EVIDENCE | Provenance and Duplicates | Critical |
| 37 | 04_OBSERVATION_AND_EVIDENCE | Reliability and Quality | Critical |
| 38 | 05_PROBABILISTIC_INFERENCE | Approximation and Failure Semantics | Critical |
| 39 | 05_PROBABILISTIC_INFERENCE | Association Enumeration | Critical (Tier 2) |
| 40 | 05_PROBABILISTIC_INFERENCE | Lag Boundary Checkpoint | Critical |
| 41 | 05_PROBABILISTIC_INFERENCE | Branch and Bound | Critical |
| 42 | 05_PROBABILISTIC_INFERENCE | Fixed-Lag Smoothing | Critical (Tier 2) |
| 43 | 05_PROBABILISTIC_INFERENCE | FL-RBPF Specification | **Critical (Benchmark)** |
| 44 | 05_PROBABILISTIC_INFERENCE | Importance Weighting | Critical (Tier 2) |
| 45 | 05_PROBABILISTIC_INFERENCE | Joint Probability Model | Critical (Tier 2) |
| 46 | 05_PROBABILISTIC_INFERENCE | Murty Assignment | Critical |
| 47 | 05_PROBABILISTIC_INFERENCE | Particle Model | Critical (Tier 2) |
| 48 | 05_PROBABILISTIC_INFERENCE | Particle Population and Budgets | Critical |
| 49 | 05_PROBABILISTIC_INFERENCE | Resampling and Rejuvenation | Critical (Tier 2) |
| 50 | 05_PROBABILISTIC_INFERENCE | Square-Root UKF | Critical (Tier 2) |
| 51 | 05_PROBABILISTIC_INFERENCE | ADR — Synthetic G6 Acceptance | Critical |
| 52 | 06_BELIEF_AND_WORLD_MODEL | Belief Revision | Critical (Tier 3) |
| 53 | 06_BELIEF_AND_WORLD_MODEL | Belief State | Critical |
| 54 | 06_BELIEF_AND_WORLD_MODEL | Event Model | Critical |
| 55 | 06_BELIEF_AND_WORLD_MODEL | Predictive World Model | Critical |
| 56 | 06_BELIEF_AND_WORLD_MODEL | Temporal Dynamics | Critical |
| 57 | 06_BELIEF_AND_WORLD_MODEL | Uncertainty Propagation | Critical (Tier 3) |
| 58 | 07_ADAPTIVE_INTELLIGENCE | Active Perception | High |
| 59 | 07_ADAPTIVE_INTELLIGENCE | Adaptive Computation | High |
| 60 | 07_ADAPTIVE_INTELLIGENCE | Computation Control Loop | High (Tier 4) |
| 61 | 07_ADAPTIVE_INTELLIGENCE | Decision and Abstention | High (Tier 4) |
| 62 | 07_ADAPTIVE_INTELLIGENCE | Value of Information | High (Tier 4) |