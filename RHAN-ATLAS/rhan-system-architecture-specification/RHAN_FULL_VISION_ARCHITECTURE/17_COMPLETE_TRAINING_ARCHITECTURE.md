# 17 — Complete Training Architecture

## 1. Principles

1. **Semantics before scale:** every learned output has a defined meaning and a target with known provenance before it is trained.
2. **Structure is never trained.** Canonicalisation, gate, set-invariance, tri-state provenance, ledger derivation are code, tested, and frozen (lesson V3/V3.1).
3. **Belief-level supervision** (lesson V3) wherever a valid reference or teacher exists, with explicit labelling of *what kind* of reference it is (exact / teacher-relative / none).
4. **Baselines and gates:** each stage has a baseline and a beat-the-baseline gate (lesson Stage 1C, V1/V2).
5. **No test leakage:** development, calibration, and locked test splits are fixed *by sequence and by object identifier* before any stage runs. Exposed test sets are not reused for new confirmatory claims.
6. **Real vs. synthetic honesty:** every training example is tagged with its supervision type (§4).

## 2. Curriculum and dependency graph

```mermaid
flowchart TB
  S0["Stage 0: Data contracts, splits, ledgers, synthetic generators, structural test-suite"]
  S1["Stage 1: Visual representation (adapters, multi-view consistency, quality head)"]
  S2["Stage 2: Object-centric perception and association"]
  S3["Stage 3: Relation and reliability supervision"]
  S4["Stage 4: Evidence heads and aggregation (belief-state supervision)"]
  S5["Stage 5: Belief revision, conflict, uncertainty"]
  S6["Stage 6: World model (viewpoint dynamics then full dynamics)"]
  S7["Stage 7: Active perception and compute policies"]
  S8["Stage 8: Multimodal onboarding (per modality)"]
  S9["Stage 9: Continual learning protocol"]
  S10["Stage 10: Joint fine-tuning (constrained)"]
  S11["Stage 11: Calibration and threshold setting"]
  S12["Stage 12: Final validation on locked splits"]
  S0 --> S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S10 --> S11 --> S12
  S3 --> S5
  S2 --> S6
  S4 --> S8
  S10 --> S9
  S8 --> S10
  S9 --> S11
```

Checkpoint interfaces are listed in §5.

## 3. Stage specifications

### Stage 0 — Foundations (no learning)
* Implement OBM, canonicalisation, gate logic, ledger, relation store, deterministic relations, ELA baseline (DeepSets), structural test-suite.
* Freeze split manifests (hashed): `DEV`, `VAL` (model selection), `CAL` (calibration), `LOCKED_TEST` (touched once per preregistered claim).
* Synthetic generators for relation/belief supervision (exact reference inference), re-implemented from the V3/V3.1 generator contract; extended with *visual* variants (below).

### Stage 1 — Visual representation
* **Backbone:** external self-supervised ViT, frozen. **Adapters:** LoRA r=16 on last 4 blocks, projection to 384.
* **Objectives:** multi-view consistency (InfoNCE on same-instance views using CO3D poses, hard negatives from same-category different-instance), masked-token feature prediction with heteroscedastic $\sigma$, quality head on *controlled corruptions* applied to real frames.
* **Data:** CO3D training split (sequence-disjoint from DEV/VAL/CAL/TEST), ≥ 10 object categories; corruptions generated on the fly (blur, exposure, JPEG, occlusion crop).
* **Output:** `ckpt_visual_v1` (adapters, $\sigma$ head, quality head). **Gate:** linear-probe accuracy on held-out categories not below the frozen backbone by > 1 pp; calibrated $\sigma$.

### Stage 2 — Object-centric perception and association
* Slot-attention proposals + mask decoder (weak supervision: CO3D masks; self-supervision: DINO-feature reconstruction), **geometric consistency** across views (reprojected 3D centres), **association** (assignment NLL with hard negatives; new-entity prior trained with held-out instances as "new").
* **Data:** CO3D multi-view sequences (instance identity known), plus *distractor compositions* constructed by pasting same-category different-instance (labelled `CONSTRUCTED`).
* **Output:** `ckpt_object_v1`. **Gate:** association accuracy and calibration; mask IoU; identity-split detection AUC.

### Stage 3 — Relation and reliability supervision
* **Pair head** (acquisition-valid features only). Targets: exact duplicates (hash), near-duplicates *by construction* (known transform: crop/resize/JPEG/colour), same-session (CO3D sequence ids), different-source (cross-sequence), plus synthetic ground truth where the generator defines shared sources. **Dependence strength** via the provenance-memory empirical-Bayes pipeline (needs labelled episodes: error correlations measured on DEV).
* **Information head** (overlap/complementarity): teacher-relative targets (privileged teacher posterior differences).
* **Reliability heads:** quality (controlled degradations), informativeness (teacher information gain), trust (source error statistics; synthetic misleading-source generators; verified verdicts where present).
* **Ablations built in:** embedding-similarity-as-feature (to document the harm), no-forensic-feature variant.
* **Output:** `ckpt_relations_v1`. **Gate:** relation calibration; incremental AUC of reliability over confidence; no use of reference-model errors as labels.

### Stage 4 — Evidence heads and aggregation
* **Evidence heads** $g_\theta$: trained with the *semantic log-likelihood* objective and **belief-state supervision** (forward KL to reference/teacher posterior over evidence subsets).
* **Aggregator:** base term fixed; $\delta_\theta$, $\chi_\theta$ trained with zero-init; gate against baseline.
* **Subset curriculum:** subsets of size 1→full; subsets with duplicates, near-duplicates, shared-source clusters, complementary pairs, misleading items, verified-untrusted items (synthetic) and constructed analogues in CO3D (duplicate insertion, near-dup insertion, swapped-instance views labelled `INJECTED`).
* **Output:** `ckpt_evidence_v1`. **Gate:** beats mean-feature/DeepSets baseline on NLL, ECE, selective risk (paired bootstrap), or provides a structural property at ≤ 1 pp cost.

### Stage 5 — Belief revision, conflict, uncertainty
* **Belief trajectory supervision:** teacher posteriors at each step of random evidence orderings; **revision-gate** parameters; conflict detection thresholds; explanation-weight models using *injected conflicts with known cause* (constructed).
* **Uncertainty:** epistemic ensemble (K=4), Dirichlet strength via evidential regularisation, decomposition validation on synthetic data with known sources of uncertainty.
* **Output:** `ckpt_belief_v1`. **Gate:** order-invariance (static) tests; conflict preservation tests; calibration; abstention curves.

### Stage 6 — World model
* **6a (CO3D, viewpoint dynamics):** train PWM with camera motion as action to predict slot summaries/evidence from new viewpoints; ELBO with free-bits, ensemble heads; conformal calibration per horizon.
* **6b (simulation/dynamic data; `REQUIRES_AUTHORISATION` for any external dynamic dataset):** full dynamics, interactions, events, change-points, SCM-known counterfactual data.
* **Output:** `ckpt_world_v1a`, later `v1b`. **Gate:** predictive NLL/coverage vs. persistence baseline ("nothing changes") and a non-relational baseline; surprise detection AUC on injected changes.

### Stage 7 — Active perception and compute
* **Evidence simulator** from CO3D (pose → evidence) pairs; **MC-VOI teacher** run with the real ELA/BSM; **policy distillation**; **compute controller** distillation from tier oracle; optional RL in simulator.
* **Environment:** *retrieval environment* — an episode reveals one view; the agent chooses which of the held frames to request; costs per request.
* **Output:** `ckpt_policy_v1`. **Gate:** beats random and fixed-heuristic (farthest-view, uncertainty-greedy) acquisition at equal cost; VOI-realised correlation.

### Stage 8 — Multimodal onboarding (per modality, Milestone F)
Modality Onboarding Protocol (file 03 §11); ELA/BSM frozen.

### Stage 9 — Continual learning protocol
Domain adapters, replay, distillation, promotion gate (file 15 §6). Exercised on a *sequence of domains* in a continual-learning regression suite.

### Stage 10 — Joint fine-tuning (constrained)
Only after stages 1–7 pass their gates. Low LR (1e-5 adapters, 3e-5 heads), **gradient firewalls** (§5 of file 18) retained, structural components frozen, all stage-gates re-run for regression; early stopping on VAL composite metric. Joint objective = weighted sum of stage losses with GradNorm-style balancing capped to ±2× of the initial weights. Purpose: resolve interface mismatches, **not** to relearn components.

### Stage 11 — Calibration
Temperature/vector scaling, isotonic for relation heads, conformal sets/risk control thresholds on `CAL`; evaluate on `VAL`. Policy-induced calibration under the acquisition policy.

### Stage 12 — Final validation
`LOCKED_TEST` evaluation against the preregistered acceptance matrix (file 24), *once*; results reported at their actual claim level.

## 4. Supervision taxonomy (real vs. synthetic honesty)

| Type | Examples | Where used | Caveat |
|------|---------|-----------|--------|
| **Direct labels** | CO3D category and instance ids, camera poses, masks, pointclouds | Stages 1,2,4 | Poses may have estimation error |
| **Weak supervision** | Same-sequence ⇒ same-instance; same-session ⇒ acquisition-related | 1,2,3 | Not exact for dependence |
| **Self-supervision** | Masked token prediction, view consistency, reconstruction in feature space | 1,2,6 | Quality of invariances unverified |
| **Geometric constraints** | Epipolar/reprojection consistency, 3D extents | 2,6 | Needs reliable poses |
| **Constructed supervision** | Injected duplicates/near-dups/swaps/corruptions on real images — *known by construction* | 3,4,5 | Distribution shift vs natural cases; **natural and perturbed reference-confusing observations kept distinct** |
| **Synthetic supervision** | Generator with exact reference posterior | 3,4,5,6b | Not evidence about real-image relations; transfer must be validated |
| **Teacher distillation** | Privileged-information teacher posteriors | 3,4,5,7 | Teacher-relative; labelled `TEACHER_RELATIVE` |
| **Human annotation** | Scene-graph relations, quality ratings, source verification | 2,3,5 | Cost; limited volume; `REQUIRES_AUTHORISATION` for new annotation |
| **Latent-variable estimation** | Partition posterior, $\rho$ posterior, OPEN-class | 3,5 | No ground truth; validated by predictive performance and synthetic recovery |

Absent in current data (to be handled explicitly, never faked): independent-source labels for natural images, natural misleading-source labels, object dynamics, depth ground truth for most frames, counterfactual ground truth outside simulators.

## 5. Shared representations and checkpoint interfaces

```mermaid
flowchart LR
  V["ckpt_visual_v1: adapters + sigma + quality (384-d tokens)"] --> O["ckpt_object_v1: slots, association (256-d)"]
  V --> R["ckpt_relations_v1: pair, strength, information heads"]
  O --> E["ckpt_evidence_v1: evidence heads, delta, chi"]
  R --> E
  E --> Bf["ckpt_belief_v1: revision gates, conflict, uncertainty"]
  O --> W["ckpt_world_v1: PWM"]
  Bf --> P["ckpt_policy_v1: VOI policy, compute controller, simulator"]
  W --> P
```

* **Shared:** backbone+adapters (all stages; later stages *read* tokens via frozen interface), entity slots (EAE, ELA, PWM), the ETI contract.
* **Specialised:** relation heads, evidence heads (own parameters), conflict models, policies.
* **Interface rule:** each checkpoint declares `{input_schema_hash, output_schema_hash, trained_on_split_manifest_hash, gate_results}`; downstream stages refuse upstream checkpoints whose gate flags are not PASS.

**Gradient firewall policy:** (i) evidence/belief losses do not backpropagate into the encoder adapters except in Stage 10 with LR cap; (ii) relation heads receive no gradients from task loss; (iii) policy training uses frozen ELA/BSM (they act as the environment's inference); (iv) world-model losses do not backpropagate into association (stop-gradient on assignments) except in Stage 10.

## 6. Training schedule (reference configuration)

| Stage | Hardware | Duration (ref.) | Optimiser | LR | Data size |
|-------|---------|-----------------|-----------|----|-----------|
| 1 | 1×24GB | 12–24 h | AdamW | 1e-4 | CO3D subset, ~50k frames |
| 2 | 1×24GB | 24–48 h | AdamW | 3e-4 slots, 1e-4 others | ~20k sequences-views |
| 3 | 1×24GB | 8–16 h | AdamW | 3e-4 | pair/episode sets, ~1M pairs |
| 4 | 1×24GB | 12–24 h | AdamW | 3e-4 | ~200k constructed + synthetic episodes |
| 5 | 1×24GB | 8–16 h | AdamW | 1e-4 | trajectories from Stage 4 data |
| 6a | 1×24GB (2×) | 24–48 h | AdamW | 3e-4 | CO3D pose-conditioned |
| 7 | 1×24GB + CPU | 12–24 h | AdamW | 3e-4 | logged episodes |
| 10 | 4×80GB (or 1×24GB, grad-accum) | 24–72 h | AdamW | 1e-5/3e-5 | mix |
| 11 | CPU/1 GPU | <2 h | — | — | `CAL` |

*Minimum demonstration* (§23): Stages 0–5 only.

## 7. Failure policy
If a stage gate fails, the system keeps the **previous stage's simpler fallback** (e.g., DeepSets aggregation, conservative cluster prior, no learned relation head) and the capability manifest records the component as `DISABLED_GATE_FAILED`. The architecture is designed so that all learned refinements are removable (graceful degradation, file 01 §6).
