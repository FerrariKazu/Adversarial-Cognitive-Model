# Prioritized Visual Coverage Matrix — v2 (2026-11-29)

**Status:** RECORD · **Version:** 2.3 · **Date:** 2026-11-30
**Predecessors (preserved, unchanged):** `visual_coverage_matrix.md` (99.4% per-document
diagram gap across 157 docs), `prioritized_diagram_plan.md` (per-document rollout plan).
**What changed in v2.1:** the corpus and the component inventory are reconciled with the
shipped portal, the Batch 6 rewrites are recorded, and the acceptance section reports what was
actually verified instead of the stale counts carried by v2.0.
**What changed in v2.2:** every remaining hand-authored SVG illustration was replaced with
semantic HTML (Batch 7). The legacy figures painted dot-grid pattern fills behind their own
labels and set type at 8–9 SVG user units, which the 1200-unit viewBox scaled to roughly
7–9.6 CSS pixels. All 23 illustration components now render as real HTML text through the
shared `ProcessFigure` / `FigureCardGrid` / `FigureNote` primitives, so no label can be
decoration, clipped, or scaled below the 10 px floor.
**What changed in v2.3:** two defects that v2.2 did not catch. The two analytical SVG plots
still scaled below 1:1 on a narrow viewport, leaving 4.4–5.3 px text — the browser harness
reported CSS `font-size` and therefore could not see a viewBox downscale, so it now measures
the effective size. And a snake_case schema name such as `same_entity` was typeset as algebra
("same" with the subscript "entity"); the detector now separates a symbol-like base from an
ordinary word, and the change was diffed against the previous behaviour over all 206
documents with zero formula regressions.

---

## Scope correction

v1 measured coverage against 157 docs and v2.0 against 170. The shipped generator now embeds
**206 blueprint documents in 21 categories** (`00_PROJECT_CHARTER` … `19_LIMITATIONS_AND_DEFERRED_CAPABILITIES`
plus the root documents). Every embedded document is byte-identical to its source file and
carries a content hash; `npm run docs:check` fails if the bundle drifts from the tree.

`MANIFEST.sha256` covers 314 recorded artifacts. The `rhan-system-architecture-specification/`
portal tree stays outside the manifest scope, as recorded in `RHAN-ATLAS/README.md`, pending a
provenance decision. The bundled `RHAN_FULL_VISION_ARCHITECTURE/` dossier is **not** cited as
authority anywhere in the portal.

## Priority order (highest first)

| # | Concept area | Anchor documents | First diagram to build | Acceptance condition | State |
|---|---|---|---|---|---|
| 1 | Complete system architecture (layer stack, data path) | `MASTER_SPECIFICATION.md`, `02_SYSTEM_ARCHITECTURE/*` | Layered architecture overview with authority levels (L0–L3) | Every 00–19 group appears exactly once; arrows labeled with contract artifacts | ✅ `ObservationToBelief` |
| 2 | Component relationships & authority | `02_SYSTEM_ARCHITECTURE/`, `16_ARCHITECTURE_DECISIONS/` | Component graph annotated with ADR references | Each edge cites its ADR or spec section | ✅ Atlas A1–A6 |
| 3 | Perception pipeline (Wave 3) | `03_PERCEPTION/VISUAL_ENCODER.md`, `IMAGE_TO_FACTOR_PIPELINE.md` | RGB → preprocess → DINOv2 → heads → detection-factor pipeline | Steps match the contract-verified implementation; header states G5 NOT RUN | ✅ `ImageToFactorPipeline` |
| 4 | Discrete assignment (Murty + B&B, residual bound) | `05_PROBABILISTIC_INFERENCE/MURTY_ASSIGNMENT.md`, `BRANCH_AND_BOUND.md` | Enumeration flow with additive vs non-additive branches | Residual bound shown as probability-mass bound (not cost bound) | ✅ `MultiHypothesisDataAssociation` |
| 5 | FL-RBPF lifecycle | `05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md` §1 | 8-step epoch lifecycle (exists on `/fl-rbpf-spec`, labelled illustration) | Step order matches §1 exactly; C1-C statuses shown | ✅ `FlRBPFParticleLifecycle` |
| 6 | Evidence & dependence model | `04_OBSERVATION_AND_EVIDENCE/DEPENDENCE_MODEL.md`, `12_SCHEMAS/evidence_factor.schema.json` | Factor-group dependence graph incl. `same_content` | Relation-type set matches the schema enum after AI-013 resolution | ✅ `EvidenceRelationships` |
| 7 | Belief revision & world model | `06_BELIEF_AND_WORLD_MODEL/*` | Belief-state update loop with snapshot versioning | Snapshot write/restore path shown; register AI items referenced | ✅ `BeliefRevision`, `BeliefSnapshot` |
| 8 | Active perception & resource governance | `07_ADAPTIVE_INTELLIGENCE/*` | VOI-driven sensing loop | VOI sign convention matches register derivation D.1 | ✅ `ActivePerceptionLoop`, `ValueOfInformation` |
| 9 | Causal inference | `08_CAUSAL_REASONING/*` | SCM → intervention → claim-validation flow | Distinguish validated vs claimed causal statements | ✅ `StructuralCausalReasoning` |
| 10 | Memory & episodic store | `09_MEMORY/*` | Write-path/read-path with dedup | Canonicalization step (retransmission collapse) visible | ✅ `UnifiedMemoryArchitecture`, `EpisodicWorldStateMemory`, `MemoryHierarchy` |
| 11 | Gate dependency and training | `14_VALIDATION/ACCEPTANCE_MATRIX.md`, `10_TRAINING/*` | Gate chain + 16-stage training architecture | Gate verdicts read from one shared selector; losses bind to named parameter groups | ✅ `GateDependency`, `SupervisionAndDataArchitecture`, `MultiObjectiveTrainingArchitecture`, `TrainingDataFlow` |

## Implemented scientific illustrations (23 components + 2 analytical plots)

**Total unique illustration components: 23** (`src/components/illustration/`), plus **2
analytical plot components** (`EssAnalyticPlot`, `LagWindowDiagram`). Every one of the 23 is
imported by a page; none is a clone of another, and every figure carries a canonical source
link.

### Rendering contract (all 23 components)

Every illustration renders through `IllustrationFigure`: a title, the "Illustration · not
normative" role label, the body, a caption, and the canonical source links. The body uses the
shared primitives in `src/components/ProcessFigure.tsx`:

| Primitive | Use |
|---|---|
| `ProcessFigure` | An ordered sequence as numbered rows (pipelines, lifecycles, epochs) |
| `FigureCardGrid` | An unordered group of 1, 2, or 3 cards (taxonomies, contrasts, contracts) |
| `FigureNote` | A caveat or call-out line, tinted by tone |

No component contains a raw `<svg>`, a `<pattern>`, a `fill="url(#…)"` paint server, a
gradient, or a `fontSize` attribute. Equations are rendered with `MathText` and validated by
`renderKatex`, so an unparseable expression falls back to its source notation and is reported
as a route failure by the browser harness. `tests/components.test.cjs` enforces the contract:
a `<figure>`, the caption, the source link, no pattern fill, and no label below 10 px.

### Batch 1 — First Visual Expansion

| # | Illustration | Page | Source | Status |
|---|---|---|---|---|
| A | **ObservationToBelief** | Architecture Atlas / Overview | `00_PROJECT_CHARTER/SYSTEM_IDENTITY.md`, `02_SYSTEM_ARCHITECTURE/INFORMATION_FLOW.md`, `02_SYSTEM_ARCHITECTURE/SUBSYSTEM_REGISTRY.md`, `02_SYSTEM_ARCHITECTURE/SYSTEM_CONTRACT.md` | ✅ Integrated |
| B | **BeliefSnapshot** | Architecture Atlas / belief section, FL-RBPF Spec | `02_SYSTEM_ARCHITECTURE/CANONICAL_WORLD_STATE.md`, `06_BELIEF_AND_WORLD_MODEL/BELIEF_STATE.md` | ✅ Integrated |
| C | **ImageToFactorPipeline** | Architecture Atlas / perception section, FL-RBPF Spec | `03_PERCEPTION/IMAGE_TO_FACTOR_PIPELINE.md`, `03_PERCEPTION/VISUAL_ONTOLOGY_V1.md`, `04_OBSERVATION_AND_EVIDENCE/EVIDENCE_FACTOR_MODEL.md` | ✅ Integrated |

### Batch 2 — Second Visual Expansion

| # | Illustration | Page | Source | Status |
|---|---|---|---|---|
| D | **EvidenceRelationships** | Architecture Atlas / evidence section, FL-RBPF Spec | `04_OBSERVATION_AND_EVIDENCE/COMPLEMENTARITY.md`, `DEPENDENCE_MODEL.md`, `CONFLICT_MODEL.md`, `EVIDENCE_FACTOR_MODEL.md`, `RELIABILITY_AND_QUALITY.md`, `PROVENANCE_AND_DUPLICATES.md` | ✅ Integrated |
| E | **BeliefRevision** | Architecture Atlas / section a7 | `06_BELIEF_AND_WORLD_MODEL/BELIEF_REVISION.md` | ✅ Integrated |
| F | **StructuralCausalReasoning** | Architecture Atlas / section a9 | `08_CAUSAL_REASONING/INTERVENTION_MODEL.md`, `08_CAUSAL_REASONING/CAUSAL_VALIDATION.md` | ✅ Integrated |

### Batch 3 — Third Visual Expansion

| # | Illustration | Page | Source | Status |
|---|---|---|---|---|
| G | **ActivePerceptionLoop** | Architecture Atlas / section a8 | `07_ADAPTIVE_INTELLIGENCE/ACTIVE_PERCEPTION.md`, `07_ADAPTIVE_INTELLIGENCE/VALUE_OF_INFORMATION.md` | ✅ Integrated |
| H | **ValueOfInformation** | Architecture Atlas / adaptive section | `07_ADAPTIVE_INTELLIGENCE/VALUE_OF_INFORMATION.md`, `ACTIVE_PERCEPTION.md`, `DECISION_AND_ABSTENTION.md`, `14_VALIDATION/ARCHITECTURAL_INCONSISTENCY_REGISTER.md` | ✅ Integrated — register convention (expected loss reduction), AI-002 remains OPEN |
| I | **AdaptiveComputationDecisionControl** | Architecture Atlas / section a10 | `07_ADAPTIVE_INTELLIGENCE/ADAPTIVE_COMPUTATION.md`, `07_ADAPTIVE_INTELLIGENCE/DECISION_AND_ABSTENTION.md` | ✅ Integrated |

### Batch 4 — Fourth Visual Expansion

| # | Illustration | Page | Source | Status |
|---|---|---|---|---|
| J | **UnifiedMemoryArchitecture** | Architecture Atlas / section a10 | `09_MEMORY/EPISODIC_MEMORY.md`, `09_MEMORY/WORLD_STATE_MEMORY.md`, `09_MEMORY/SEMANTIC_MEMORY.md`, `09_MEMORY/PROCEDURAL_MEMORY.md` | ✅ Integrated |
| K | **EpisodicWorldStateMemory** | Architecture Atlas / section a10 | `09_MEMORY/EPISODIC_MEMORY.md`, `09_MEMORY/SEMANTIC_MEMORY.md`, `09_MEMORY/WORLD_STATE_MEMORY.md`, `09_MEMORY/PROCEDURAL_MEMORY.md` | ✅ Integrated |
| L | **ContinualLearningModelEvolution** | Architecture Atlas / section a10 | `09_MEMORY/CONTINUAL_LEARNING.md`, `10_TRAINING/CHECKPOINT_AND_MODEL_REGISTRY.md` | ✅ Integrated |

### Batch 5 — Fifth Visual Expansion

| # | Illustration | Page | Source | Status |
|---|---|---|---|---|
| M | **SupervisionAndDataArchitecture** | Architecture Atlas / section a12 | `10_TRAINING/DATA_AND_SUPERVISION.md`, `10_TRAINING/OBJECTIVES_AND_LOSSES.md`, `10_TRAINING/CALIBRATION.md` | ✅ Rewritten from canonical sources |
| N | **MultiObjectiveTrainingArchitecture** | Architecture Atlas / section a12 | `10_TRAINING/TRAINING_ARCHITECTURE.md`, `10_TRAINING/OBJECTIVES_AND_LOSSES.md` | ✅ Rewritten — 16 canonical stages, real loss contracts, no invented S0–S12 |

### Batch 6 — Gate, memory and training rewrite

| # | Illustration | Page | Source | Status |
|---|---|---|---|---|
| O | **GateDependency** | Architecture Atlas / section a11 | `14_VALIDATION/ACCEPTANCE_MATRIX.md` | ✅ Rewritten — gate verdicts read from the shared selector, not hard-coded |
| P | **MemoryHierarchy** | Architecture Atlas / section a10 | `MASTER_SPECIFICATION.md`, `09_MEMORY/EPISODIC_MEMORY.md`, `SEMANTIC_MEMORY.md`, `WORLD_STATE_MEMORY.md`, `PROCEDURAL_MEMORY.md`, `14_VALIDATION/ARCHITECTURAL_INCONSISTENCY_REGISTER.md` | ✅ Rewritten — four documented stores; uncertainty/provenance named as a fifth class but undefined under AI-005 (OPEN) |
| Q | **TrainingDataFlow** | Architecture Atlas / section a12 | `10_TRAINING/TRAINING_ARCHITECTURE.md`, `DATA_AND_SUPERVISION.md`, `OBJECTIVES_AND_LOSSES.md`, `CALIBRATION.md`, `14_VALIDATION/ACCEPTANCE_MATRIX.md` | ✅ Rewritten — validation-only calibration, locked-test isolation |

### Batch 7 — Legacy SVG elimination

Thirteen components still carried hand-authored SVG when v2.1 was written. Each was replaced
with semantic HTML built from the shared primitives, and each was re-grounded in the canonical
ATLAS documents at the same time. The source references below are the ones the rewritten
components cite.

| # | Illustration | Canonical documents read for the rewrite | Status |
|---|---|---|---|
| R | **ActivePerceptionLoop** | `07_ADAPTIVE_INTELLIGENCE/ACTIVE_PERCEPTION.md`, `VALUE_OF_INFORMATION.md`, `COMPUTATION_CONTROL_LOOP.md`, `16_ARCHITECTURE_DECISIONS/ADR_008_SENSING_COMPUTE.md`, register AI-002 | ✅ Rewritten — ΔVOI convention with the AI-002 OPEN note retained |
| S | **AdaptiveComputationDecisionControl** | `07_ADAPTIVE_INTELLIGENCE/ADAPTIVE_COMPUTATION.md`, `COMPUTATION_CONTROL_LOOP.md`, `DECISION_AND_ABSTENTION.md`, `16_ARCHITECTURE_DECISIONS/ADR_008_SENSING_COMPUTE.md` | ✅ Rewritten — VCC-C/VCC-DAG references dropped; only canonical contracts cited |
| T | **BeliefRevision** | `06_BELIEF_AND_WORLD_MODEL/BELIEF_REVISION.md` | ✅ Rewritten |
| U | **BeliefSnapshot** | `02_SYSTEM_ARCHITECTURE/CANONICAL_WORLD_STATE.md`, `06_BELIEF_AND_WORLD_MODEL/BELIEF_STATE.md` | ✅ Rewritten — `entities` marked as a projection |
| V | **ContinualLearningModelEvolution** | `09_MEMORY/CONTINUAL_LEARNING.md`, `10_TRAINING/CHECKPOINT_AND_MODEL_REGISTRY.md`, `10_TRAINING/TRAINING_ARCHITECTURE.md` | ✅ Rewritten — LoRA/distillation/replay claims removed; the canonical scope, process, registry and drift monitors replace them |
| W | **EpisodicWorldStateMemory** | `09_MEMORY/EPISODIC_MEMORY.md`, `09_MEMORY/WORLD_STATE_MEMORY.md`, `02_SYSTEM_ARCHITECTURE/CANONICAL_WORLD_STATE.md` | ✅ Rewritten |
| X | **EvidenceRelationships** | `04_OBSERVATION_AND_EVIDENCE/COMPLEMENTARITY.md`, `DEPENDENCE_MODEL.md`, `CONFLICT_MODEL.md`, `EVIDENCE_FACTOR_MODEL.md` | ✅ Rewritten — one card per relation kind, each with what it is not |
| Y | **FixedLagSmoothing** | `05_PROBABILISTIC_INFERENCE/FIXED_LAG_SMOOTHING.md`, `FL_RBPF_SPECIFICATION.md` | ✅ Rewritten — C1-C PARTIAL verification figures retained |
| Z | **FlRBPFParticleLifecycle** | `05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md` §1 | ✅ Rewritten — the eight normative steps in order; the ESS condition stated inside step 4, not as an extra stage |
| AA | **ImportanceWeightsESS** | `05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md` §1, `RESAMPLING_AND_REJUVENATION.md` §1 | ✅ Rewritten |
| AB | **MultiHypothesisDataAssociation** | `05_PROBABILISTIC_INFERENCE/MURTY_ASSIGNMENT.md`, `BRANCH_AND_BOUND.md` | ✅ Rewritten — the residual bound is shown as a probability-mass bound, and L_cost and U_sum are kept apart |
| AC | **ResamplingMH** | `05_PROBABILISTIC_INFERENCE/RESAMPLING_AND_REJUVENATION.md`, `FL_RBPF_SPECIFICATION.md` | ✅ Rewritten — the retained-lag target is named as an approximate target, not a posterior |
| AD | **StructuralCausalReasoning** | `08_CAUSAL_REASONING/INTERVENTION_MODEL.md`, `CAUSAL_VALIDATION.md` | ✅ Rewritten — IDENTIFIED / PARTIALLY_IDENTIFIED / NOT_IDENTIFIED / OUT_OF_SCOPE separated |
| AE | **UKFEntityState** | `05_PROBABILISTIC_INFERENCE/UKF_AND_CONTINUOUS_STATE.md` | ✅ Rewritten — the QR-only update replaces the old "Cholesky/QR" wording |
| AF | **UnifiedMemoryArchitecture** | `09_MEMORY/EPISODIC_MEMORY.md`, `SEMANTIC_MEMORY.md`, `WORLD_STATE_MEMORY.md`, `PROCEDURAL_MEMORY.md`, `02_SYSTEM_ARCHITECTURE/SUBSYSTEM_REGISTRY.md` | ✅ Rewritten — four documented stores; the undefined fifth class is stated, not invented |

### Earlier FL-RBPF illustrations (preserved)

| # | Illustration | Page | Source |
|---|---|---|---|
| 1 | **FlRBPFParticleLifecycle** | FL-RBPF Spec | `05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md` §1 |
| 2 | **MultiHypothesisDataAssociation** | FL-RBPF Spec | `05_PROBABILISTIC_INFERENCE/MURTY_ASSIGNMENT.md`, `BRANCH_AND_BOUND.md` |
| 3 | **ImportanceWeightsESS** | FL-RBPF Spec | `05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md` §1 |
| 4 | **UKFEntityState** | FL-RBPF Spec | `05_PROBABILISTIC_INFERENCE/UKF_AND_CONTINUOUS_STATE.md` |
| 5 | **ResamplingMH** | FL-RBPF Spec | `05_PROBABILISTIC_INFERENCE/RESAMPLING_AND_REJUVENATION.md`, `FL_RBPF_SPECIFICATION.md` |
| 6 | **FixedLagSmoothing** | FL-RBPF Spec | `05_PROBABILISTIC_INFERENCE/FIXED_LAG_SMOOTHING.md`, `FL_RBPF_SPECIFICATION.md` |
| 7 | **EssAnalyticPlot**, **LagWindowDiagram** | FL-RBPF Spec, Atlas | Render-time extraction; analytic identity plot and window semantics |

### Distinctions preserved by all illustrations

- Observation ≠ Evidence ≠ Belief ≠ World State; documented feedback relationships only.
- `BeliefSnapshot.entities` is a projection, not a second source of truth.
- The image-to-factor pipeline preserves the distinction between measurements, entities, evidence
  and likelihood factors; no processing stage is invented.
- Every document route carries a content-derived **Document map** built from the document's own
  headings, explicitly labelled "not a runtime data flow". It adds no topology the source does
  not state.

## Acceptance record

The acceptance conditions below are the checks that actually ran against the shipped build.

| Check | Result |
|---|---|
| Documentation bundle freshness | **`npm run docs:check` passes** — 206 documents, source hash `e3af11b5c63b…`. The bundle is byte-for-byte the source tree; a stale bundle fails the gate |
| Manifest integrity | **314/314 entries OK** — `sha256sum -c MANIFEST.sha256` exits 0. The reconciliation is recorded in `VERIFICATION_LOG.md` v2.7, not applied silently |
| Gate status consistency | **One selector** (`src/lib/status.ts`) parses `14_VALIDATION/ACCEPTANCE_MATRIX.md` v1.9 and `IMPLEMENTATION_STATUS.md`. Home, FL-RBPF, Atlas and the footer read the same values. Verified: G0–G3 PASS, G4 FAIL, G5–G9 NOT RUN, C1-C PARTIAL, U-01/U-10 OPEN |
| KaTeX coverage | **0 KaTeX errors; 0 fallbacks to plain text** across all 206 documents. `tests/katex-errors.test.cjs` renders every document through the real `Markdown` pipeline and fails on any `.katex-error` node |
| Schema names are not algebra | A plain `word_word` token whose base is an ordinary English word is a schema field, an enum value, or a function name — not a subscript. `same_entity` renders as code, not as "same" with the subscript "entity". The change was diffed against the previous detector over all 206 documents: **243 tokens changed classification and 0 formulas regressed** (`scripts/diff-math-detection.cjs`) |
| Mermaid parse | **0 failures** across every route. Sequence-diagram labels are sanitised centrally (`sanitizeSequenceText`) because `;` is a statement separator in Mermaid sequence diagrams |
| Mermaid legibility | `normalizeMermaidSvg` pins each diagram to its viewBox width, so one user unit is one CSS pixel and a wide diagram scrolls instead of shrinking its labels. Measured scale is **1.0 on every diagram** (it was 0.31–0.87). The end-to-end sequence is published as two phases of five lifelines each rather than one 3,400-unit diagram |
| Analytical plot legibility | `EssAnalyticPlot` and `LagWindowDiagram` are framed by `NaturalSvgFrame`, which pins a minimum width so they never scale below 1:1. Before the fix their effective text was **4.4–5.3 px** at 390 px wide; it is now **12–13 px**. The browser harness measures effective size (`declared × renderedWidth / viewBoxWidth`), not CSS `font-size`, which cannot see a viewBox downscale |
| Duplicate DOM ids | **0** across every route. Legacy SVG pattern ids are prefixed with a per-instance `useId` |
| Horizontal overflow | **0 px** on all routes at 1440×1000 and 390×844. Long identifiers, slash-separated enum runs and unbreakable paths wrap instead of widening the page |
| Page and console errors | **0** across every route |
| Source links | **0** broken source links; no caption reports "(not in bundle)" |
| Figure legibility | **All 23 illustration components are semantic HTML.** No raw `<svg>`, no `<pattern>`, no gradient, no `fill="url(#…)"`, and no `fontSize` attribute anywhere under `src/components/illustration/`. Enforced by `tests/components.test.cjs` |
| Browser sweep | **424/424 checks pass** — 212 routes × 2 viewports. `scripts/browser-check.py` fails a route on a navigation error, a page error, a failed Mermaid render, a duplicate id, a KaTeX error, a math fallback, effective SVG text below 10 px, or horizontal overflow above 1 px |
| Build | `npm run typecheck` clean; `npm test` 27/27; `npm run build` emits a single-file artifact |

### Known gaps, stated rather than hidden

- The portal is not SVG-free. Three SVG families remain, and all three are accounted for:
  Mermaid output (rendered at 1:1), the two analytical plots (framed so they cannot shrink
  below 1:1), and KaTeX's own stretchy glyphs — a `\sqrt` is a 400,000-unit viewBox that
  renders at 55 px and contains no text.
- AI-007 (assignment-proposal contract), AI-010 (applied-factor ledger), AI-020 (executive
  architecture order and multimodal scope) and ADR-016 D-10/D-14 metadata remain open in the
  register. They are surfaced, not fixed, and no figure asserts a resolution.
- AI-002 (VOI sign and order) and AI-005 (the undefined fifth memory class) remain open. The
  affected figures state the gap and use the register's derived convention; they do not present
  it as an approved amendment.
- The portal tree is unregistered in `MANIFEST.sha256` pending a provenance decision.
