# 22 — Implementation Milestones

These are **construction milestones for the specified architecture**, not research proposals. Each milestone has a defined deliverable set, interface freeze, acceptance criteria, and a fallback if a *learned* component fails its gate (structural components have no such fallback—they must pass).

> **Governance:** Items marked `REQUIRES_AUTHORISATION` (new data acquisition, new annotation, external dynamic datasets, new locked-test claims) are **not authorised by this document**. Milestones list them as dependencies, to be approved separately.

## 0. Dependency graph

```mermaid
flowchart TB
  A["A: Reliable visual foundation"]
  B["B: Evidence intelligence core"]
  C["C: Belief-state intelligence"]
  D["D: Object-centric world modelling"]
  E["E: Adaptive perception"]
  F["F: Multimodal integration"]
  G["G: Unified RHAN"]
  A --> B --> C --> E
  A --> D
  C --> D
  D --> E
  C --> F
  D --> F
  E --> G
  F --> G
  D --> G
```

Parallelism: **D (viewpoint-dynamics part)** may start after A and run beside B/C; **F** can start per-modality after C. **E** needs B, C, D.

## 1. Cross-cutting engineering tracks (start in A, finish by G)

| Track | Content |
|-------|---------|
| **T-Audit** | Trace, hash chain, `audit.*` tools (A: trace; B: accounting; C: revision; G: full) |
| **T-Memory** | A: episodic; B: provenance memory; C: semantic + quarantine; D: world-state; E: procedural; G: continual |
| **T-Test** | Structural property suite (property-based tests), schema contract tests, replay tests; runs in CI from day one |
| **T-Data** | Split manifests, constructed-supervision generators, teacher pipelines, synthetic generators with exact references |
| **T-Eval** | Preregistered acceptance matrix harness, paired bootstrap by sequence/object, baseline zoo (mean-feature LR, DeepSets) |

---

## Milestone A — Reliable Visual Foundation

| Field | Specification |
|-------|---------------|
| **Required components** | ENC-RGB (frozen ViT + LoRA adapters + $\sigma$ head + quality head); OBM (tri-state OR, hash canonicalisation, duplicate handling, retraction events); EAE-basic (slot proposals, association with geometry for CO3D, new-entity option, single-scene entity table); episodic memory + append-only trace; baseline classifier path (mean-feature LR and DeepSets) |
| **Dependencies** | Stage 0 and Stage 1–2 of training; split manifests; CO3D access already available; no external authorisation needed |
| **Interfaces** | ETI, ObservationRecord, DuplicateNotice, AssociationResult, EntityTable, TraceRecord (all frozen v1.0 at the end of A) |
| **Mathematical behaviour** | $h=\mathrm{SHA256}(\text{canonical})$; duplicates produce no ledger change; association posterior $a_{u,k}$ with Sinkhorn + CRP new-entity prior; token uncertainty $\sigma$ (heteroscedastic) |
| **Data requirements** | CO3D train split (sequence-disjoint from DEV/VAL/CAL/TEST), instance IDs, poses, masks; corruption generator; constructed distractor compositions |
| **Training requirements** | Stage 1 (multi-view consistency + $\sigma$ + quality), Stage 2 (mask, geometry, association). 1×24 GB GPU, ≈ 2–4 days |
| **Artifact outputs** | `ckpt_visual_v1`, `ckpt_object_v1`; baseline classifiers; split manifests + hashes; structural test-suite v1; trace tooling v1; `audit.integrity` |
| **Integration requirements** | End-to-end passive-static pipeline from raw image to association and baseline classification with full trace; schemas validated by contract tests |
| **Acceptance criteria** | **A1** hash invariance suite: 10⁵ random duplicate insertions ⇒ zero change in downstream outputs (bitwise on CPU path). **A2** linear-probe accuracy of adapters ≥ frozen backbone − 1 pp on held-out categories. **A3** association accuracy ≥ 95% (same-instance vs hard negative) and ECE ≤ 0.03; new-entity AUC ≥ 0.95. **A4** mask IoU ≥ 0.80. **A5** $\sigma$ calibration: reliability slope in [0.8,1.2]. **A6** replay of 100% of test epochs reproduces outputs. **A7** baseline classifier reproduces Stage-1C-type numbers within CI (sanity) |
| **Known limitations** | Appearance-only identity when poses absent; depth sparse; no relation inference; baseline-only classification. *Stage 1C negative result stands; A does not claim superiority.* |

---

## Milestone B — Evidence Intelligence Core

| Field | Specification |
|-------|---------------|
| **Required components** | ERP (deterministic relations; pair head on acquisition-valid features; source-cluster partition sampler; empirical-Bayes strength; information head; gate certificates); ELA (evidence heads, quality/informativeness/trust heads, regime mixture, cluster-aware aggregator, $\delta_\theta$, $\chi_\theta$ behind gates, accounting, sufficiency inputs); provenance memory v1; DeepSets baseline retained |
| **Dependencies** | A complete; provenance memory writes need labelled episodes (`DEV`) |
| **Interfaces** | Relation, RelationGraph, GateCertificate, EvidenceItem, EvidencePosterior, EvidenceAccounting (freeze v1.0) |
| **Mathematical behaviour** | $\tilde\ell$ regime mixture; $\psi_c=\frac1{1+(n_c-1)\rho_c}\sum\tilde\ell+\delta_\theta$; complementarity term; relation marginalisation $N_{\mathrm{MC}}=32$; leave-out accounting; bounded cluster influence $L_c$; dominance test |
| **Data requirements** | Constructed episodes on CO3D: exact duplicates, near-duplicates with certified transforms, same-session vs cross-source pairs, injected swapped-instance views (`INJECTED`), natural and perturbed reference-confusing views *separately tagged*; synthetic generator with exact references and shared sources; privileged-teacher posteriors (K=5 ensemble) |
| **Training requirements** | Stage 3 (relations, reliability), Stage 4 (evidence heads, aggregation, belief supervision). 1×24 GB, ≈ 1–2 days per stage |
| **Artifact outputs** | `ckpt_relations_v1`, `ckpt_evidence_v1`; provenance-memory snapshot; ablation report (embedding-similarity feature, no-forensic, $\delta\equiv0$, $\chi\equiv0$, K=2 mixture *not* included—rejected); baseline comparison report |
| **Integration requirements** | Full evidence pipeline on constructed and synthetic data; accounting produces leave-out outputs; trace includes all relation provenance; fallback path (DeepSets + conservative cluster prior) selectable by flag |
| **Acceptance criteria** | **B1** exact-duplicate invariance bitwise (structural). **B2** verified-untrusted invariance bitwise under certified preconditions; certificate logic unit-tested for all 4 precondition failures. **B3** permutation invariance bitwise. **B4** near-duplicate: $\lvert\Delta\log p\rvert\le0.05$ nats for construction-certified near-duplicates; detection AUC ≥ 0.97. **B5** synthetic: shared-source recovery F1 ≥ 0.9; $\rho$ MAE ≤ 0.1. **B6** real-data dependence: held-out NLL improved vs both $\rho\equiv0$ and $\rho\equiv1$ (paired bootstrap CI excludes 0). **B7** synthetic posterior quality: mean KL to exact reference ≤ 50% of DeepSets baseline. **B8** complementarity: ≥ 30% KL reduction vs DeepSets on synergy sets, no degradation elsewhere. **B9** reliability: incremental AUC over confidence ≥ 0.05, CI>0. **B10** recognition non-inferiority vs mean-feature LR (margin −1 pp, 95% CI). Any ELA component failing its gate is **disabled** and manifest-flagged |
| **Known limitations** | Real-image dependence grounded in empirical error correlation and constructed settings only; teacher-relative targets; natural misleading-source labels absent; M2 remains conditional |

---

## Milestone C — Belief-State Intelligence

| Field | Specification |
|-------|---------------|
| **Required components** | BSM (entity hypotheses with Dirichlet/Beta/Gaussian posteriors, proposition table, branches, questions, assumptions); revision operator (6 stages, calibration gate); conflict machinery (κ, explanation weights, records); uncertainty decomposition (aleatoric/identity/relation/epistemic) with ensemble K=4; DAG v1 (classification, identification, abstention, escalation) with sufficiency vector and risk profiles; semantic memory + quarantine + consolidation; truth maintenance and retraction cascade; conformal calibration |
| **Dependencies** | B complete |
| **Interfaces** | BeliefState, Proposition, ConflictRecord, Question, RevisionRecord, UncertaintyReport, Decision, SufficiencyVector, CapabilityManifest (freeze v1.0) |
| **Mathematical behaviour** | Incremental evidence $\Delta\psi_c$; Dirichlet-strength update with conflict penalty; Bayes-factor conflict score κ and bipartition search; explanation weights; chain-rule uncertainty decomposition; expected-utility decisions with sufficiency gating |
| **Data requirements** | Trajectory data (random orderings) from Stage 4 data; injected conflicts with known cause (swap/perturb/different-entity); OPEN-class holdout categories (category-held-out); CAL split |
| **Training requirements** | Stage 5 (trajectory, conflict, evidential), Stage 11 (calibration). CPU-heavy; 1×24 GB, ≈ 1 day |
| **Artifact outputs** | `ckpt_belief_v1`; calibrators; conflict null-calibration tables; risk-profile threshold tables; retraction test-suite; revision-record corpus for audit |
| **Integration requirements** | Passive-static end-to-end system RHAN-C: images → decision with trace, conflict records, abstention reasons; capability manifest live; `audit.why` produces verified explanations |
| **Acceptance criteria** | **C1** static-entity order invariance bitwise. **C2** retraction ≡ never-seen (bitwise on CPU path). **C3** null evidence preserves beliefs bitwise (preservation certificate). **C4** non-monotone confidence demonstrated: conflict injection lowers $\alpha_0$ in ≥ 95% of cases. **C5** conflict detection AUC ≥ 0.95 at 5% FAR on injected conflicts; no-averaging rule: 100% of CONTESTED propositions retain ≥ 2 branches. **C6** ECE ≤ 0.03 in-distribution; conformal coverage within ±2 pp of nominal on exchangeable CAL/VAL. **C7** selective risk (AURC) not worse than DeepSets baseline (CI), and improved on conflict/dependence-heavy subsets (CI excludes 0) — *superiority on aggregate is not presumed*. **C8** abstention reason codes correct against injected failure causes ≥ 95%. **C9** citation coverage 100% on `audit.why`. **C10** OPEN-class: category-held-out AUROC ≥ 0.85 |
| **Known limitations** | Dynamic-entity incremental update approximate; open-set calibration weak; no world model yet |

---

## Milestone D — Object-Centric World Modelling

| Field | Specification |
|-------|---------------|
| **Required components** | EAE-full (persistent entity table with lifecycle, merge/split hypotheses, occlusion handling, appearance memory per viewpoint bin); scene graph with geometric and learned relations; PWM (RSSM per entity, sparse relational messages, observation model, filter with precision-additive update, dynamics classifier, particles/ensemble, surprise, events); prediction log; world-state memory; family-E and P counterfactuals (W only in simulation) |
| **Dependencies** | A (for 6a viewpoint dynamics), C (for belief interface), simulation environment (internal, no external authorisation) |
| **Interfaces** | EntityTable v2, WorldPrediction, Surprise, DynamicsClass, Intervention, CounterfactualQuery/Answer (freeze v1.0) |
| **Mathematical behaviour** | Transition $\mathrm{GRU}(\mathbf h,[\mathbf z,\mathbf a,\mathbf m,\Delta t])$; reliability-scaled observation covariance; precision-additive posterior with dependence discount; calibrated surprise; abduction–action–prediction |
| **Data requirements** | 6a: CO3D pose-conditioned sequences. 6b: **simulated dynamic scenes with known physics and SCM (internal generator)**; any real dynamic dataset `REQUIRES_AUTHORISATION` |
| **Training requirements** | Stage 6a, 6b. 1–2×24 GB, ≈ 2–4 days |
| **Artifact outputs** | `ckpt_world_v1a` (CO3D), `ckpt_world_v1b` (sim); simulator and generators; persistence and non-relational baselines; per-horizon calibrators |
| **Integration requirements** | Passive-streaming system RHAN-D: belief ↔ world model loop with epistemic tags enforced (contract tests); static entities flagged EXCHANGEABLE and bypass dynamics |
| **Acceptance criteria** | **D1** ID-switch rate ≤ 2% (simulation, occlusion included); re-identification after occlusion ≥ 90%. **D2** CO3D viewpoint prediction NLL better than "mean slot" and "persistence" baselines (CI). **D3** simulated dynamics: H=1 NLL better than persistence (CI); H=4 within 10% of oracle-dynamics gap. **D4** 90% predictive-interval coverage in [87%,93%] at H=1 and [85%,95%] for H≤8. **D5** surprise detection AUC ≥ 0.9 for injected changes; belief revision within ≤ 2 epochs of the change. **D6** scene-graph edge F1 ≥ 0.8 (sim) with calibrated edge beliefs (ECE ≤ 0.05). **D7** epistemic-tag integrity: zero PREDICTED cells in evidence inputs. **D8** null-intervention and locality consistency within tolerance; L0 queries return UNIDENTIFIED 100% |
| **Known limitations** | CO3D cannot teach object dynamics; real-world dynamics claims unavailable until authorised data used; causal layer validated only in simulation |

---

## Milestone E — Adaptive Perception

| Field | Specification |
|-------|---------------|
| **Required components** | VCC-A (evidence simulator, MC-VOI with real ELA/BSM, question decision-relevance, candidate generators for views/regions/modalities, amortised policy, stop head, safeguards); VCC-C (compute tiers, gain predictor, controller, stopping certificates, dual price updates); retrieval environment; interaction adapters (user, camera, multi-camera, simulator); procedural memory |
| **Dependencies** | B, C, D |
| **Interfaces** | AcquisitionPlan, ComputePlan, StoppingCertificate, ChannelSpec, CostTable (freeze v1.0) |
| **Mathematical behaviour** | $\mathrm{VOI}=\mathbb E[V(B')]-V(B)-C-\lambda\mathcal R$; policy distillation losses; Lagrangian compute pricing; oracle-tier labelling |
| **Data requirements** | Logged episodes from C/D systems; CO3D frame pools; simulator rollouts; measured cost tables from target hardware |
| **Training requirements** | Stage 7. 1×24 GB + CPU, ≈ 1–2 days (+ simulator RL optional) |
| **Artifact outputs** | `ckpt_policy_v1`; evidence-simulator checkpoint; cost tables; VOI calibration report; compute-savings report |
| **Integration requirements** | Active-retrieval system RHAN-E: closed loop (decision → request → new observation → revision); tracing of why-requested; safety envelope hard constraints |
| **Acceptance criteria** | **E1** reach fixed accuracy/risk target with ≥ 25% fewer acquisitions than random and ≥ 10% fewer than best heuristic (paired CI). **E2** realised/predicted gain ratio in [0.7,1.4]; Spearman ≥ 0.5. **E3** adaptive compute ≥ 40% FLOP saving vs always-T3 at ≤ 0.5 pp accuracy loss and zero decision regressions on HIGH/CRITICAL subsets. **E4** calibration holds *under the acquisition policy* (ECE ≤ 0.04). **E5** non-redundancy: repeated same-session requests have falling VOI (monotone test). **E6** hard constraints never violated in 10⁶ simulated actions |
| **Known limitations** | Non-myopic planning limited; evidence simulator valid only for training view distribution; embodied settings only in simulation |

---

## Milestone F — Multimodal Integration

| Field | Specification |
|-------|---------------|
| **Required components** | Encoders per modality (depth, pose, audio, text, other) conforming to ETI; Sensor Registry; modality onboarding protocol; modality-conditional trust priors; cross-modal association and contradiction handling; modality-dropout training |
| **Dependencies** | C (belief), D (entity-level alignment); per-modality data |
| **Interfaces** | ETI (unchanged), SensorRegistry entry schema |
| **Mathematical behaviour** | Late evidence fusion; per-modality regime mixtures; modality-group conflict test |
| **Data requirements** | Multimodal datasets with entity-level correspondence; `REQUIRES_AUTHORISATION` for acquisition; *depth*: derived/sparse from CO3D permitted for first modality |
| **Training requirements** | Stage 8 per modality, ELA/BSM frozen |
| **Artifact outputs** | Modality encoders, adapters, onboarding reports, modality trust priors |
| **Integration requirements** | Missing-modality robustness; no regression on previously validated modalities |
| **Acceptance criteria** | **F1** non-inferiority on RGB-only after each onboarding (margin 1 pp). **F2** modality-dropout: accuracy drop with modality missing ≤ drop attributable to information loss in teacher. **F3** injected cross-modal contradictions detected AUC ≥ 0.9, correctly attributed ≥ 80%. **F4** no imputed evidence (contract test). **F5** modality calibration ECE ≤ 0.05. First onboarded modality: **depth** |
| **Known limitations** | Audio/text/other modalities specified, unvalidated until data authorised; cross-modal entity alignment depends on geometry/referring expressions |

---

## Milestone G — Unified RHAN

| Field | Specification |
|-------|---------------|
| **Required components** | All subsystems integrated; full MAS (five memories + continual learning protocol); full audit tools; joint fine-tuning; capability manifest; deployment bundles |
| **Dependencies** | D, E, F (and A–C) |
| **Interfaces** | Entire contract set v1.x; integration test matrix |
| **Mathematical behaviour** | Full loop of file 02 §5 |
| **Data requirements** | All prior; continual-learning domain sequence; locked test splits fixed at Stage 0 |
| **Training requirements** | Stages 9–12. 4×80 GB (or accumulation), ≈ 1–2 weeks incl. validation |
| **Artifact outputs** | `ckpt_rhan_v1`; validation dossier; claim-level register; deployment profiles (demo/research/scale) |
| **Integration requirements** | End-to-end modes (passive-static → counterfactual); graceful-degradation tests for every module off-switch; promotion gate for continual updates |
| **Acceptance criteria** | The **full acceptance matrix of file 24** at the claimed levels; **G1** every degradation switch yields a working system (contract tests); **G2** joint fine-tuning does not regress any stage gate (Δ within margins); **G3** continual-learning suite: backward transfer within margin; **G4** audit: citation coverage 100%, replay fidelity targets; **G5** capability manifest reflects actual claim levels |
| **Known limitations** | As in file 26; unified system claims are bounded by the weakest dependency |

---

## 2. Sequencing summary and effort envelope (reference team: 6–8 engineers + 2 researchers)

| Phase | Milestones | Indicative calendar |
|-------|-----------|---------------------|
| 1 | A | 8–10 weeks |
| 2 | B (+ D 6a in parallel) | 10–14 weeks |
| 3 | C | 8–10 weeks |
| 4 | D (6b), E | 12–16 weeks |
| 5 | F (depth first) | 8–12 weeks |
| 6 | G | 10–12 weeks |

Each phase ends with a **milestone review**: acceptance matrix subset, claim-level register update, capability manifest update, decision on continuation.

## 3. Release rule
No milestone is closed on the basis of an architecture description. Closure requires the **artifact outputs** to exist, the **acceptance criteria** to be evaluated on `VAL`, and—for confirmatory claims—a single, preregistered evaluation on the locked split.
