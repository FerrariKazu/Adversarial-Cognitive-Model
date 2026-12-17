# 24 — Validation and Acceptance Criteria

## 1. Claims hierarchy

For every capability, one level is recorded in the **claim-level register** and exposed in the runtime `CapabilityManifest`. A level can only be raised by evidence of the stated kind.

| Level | Name | Evidence required | Who may raise it |
|-------|------|-------------------|------------------|
| **C0** | Architecturally specified | This dossier | — |
| **C1** | Implemented | Code exists, passes unit and contract tests | Engineering lead |
| **C2** | Functionally verified | Behaves as specified on constructed/synthetic tests (including property tests of structural guarantees) | Verification lead |
| **C3** | Experimentally demonstrated | Preregistered evaluation on a held-out split with CI-based criteria met, against baselines | Research lead + independent reviewer |
| **C4** | Generalised across validated distributions | C3 repeated on ≥ 2 distinct pre-declared distributions/domains with no more than the stated degradation | Independent reviewer |
| **C5** | Deployed and operationally validated | Monitoring in deployment with calibrated drift checks and audit metrics for a defined period | Deployment authority |

**Rules:** (1) A structural guarantee is C2 once property-tested; it is not C3 (it needs no statistics) but its *usefulness* is a separate learned-capability claim. (2) Level cannot exceed the level of any dependency it relies upon (the weakest-link rule). (3) Synthetic validation caps at C2 for claims about real images, except where the claim is *about the synthetic generator*. (4) Any claim from the Stage 1D M2 condition is `DEVELOPMENT_CONDITIONAL` and cannot exceed C2.

### 1.1 Current state of the register (at architecture baseline)

| Capability | Level | Basis |
|-----------|-------|-------|
| Entire RHAN-Core | **C0** | This dossier |
| Exact-duplicate invariance (V3.1 synthetic evidence tasks) | C2 (synthetic only) | Bitwise equivalence in V3.1 |
| Verified-untrusted invariance (V3.1, validated assumptions) | C2 (synthetic only) | Bitwise equivalence in V3.1 |
| Provenance grouping helps (synthetic reference posterior) | C3 (synthetic only) | V3.1 results; **not transferable to real vision without validation** |
| Belief-state supervision helps (synthetic) | C3 (synthetic only) | V3 results (with corrected statistics) |
| Minimal dependence-aware RHAN superiority over mean-feature | **Not demonstrated (negative)** | Stage 1C: 89.33 vs 91.00; −1.67 pp [−4.33, +0.67] |
| K=2 shared-latent mixture | **Rejected** | V3.1: no justification |
| Recurrence / graph message passing as universal | **Not established** | V1/V2 |
| Everything else | C0 | — |

## 2. Verification method taxonomy

| Method | Applies to | Description |
|--------|-----------|-------------|
| **PBT** | Structural guarantees | Property-based testing with random inputs (≥ 10⁵ cases), bitwise comparison on CPU path |
| **SYN** | Inference correctness | Synthetic generator with exact reference; compare to reference posterior |
| **CON** | Constructed supervision on real images | Known-by-construction perturbations |
| **TCH** | Teacher-relative quality | Agreement with privileged teacher; not "truth" |
| **HLD** | Held-out generalisation | Locked splits; paired bootstrap by sequence/object |
| **SIM** | Dynamics, causal, active | Simulator with ground truth |
| **AUD** | Auditability | Replay, citation coverage, lineage checks |
| **OPS** | Operational | Deployment monitoring |

## 3. Acceptance matrix

Notation: **[S]** structural (must hold exactly), **[L]** learned (statistical). Thresholds are **pre-registered targets for the validation plan**; they are *design targets*, to be ratified by the preregistration process before any confirmatory run. CIs: 95% paired bootstrap over sequences, clustered by object id.

### 3.1 Perception

| ID | Property | Class | Metric / criterion | Method | Min. level |
|----|----------|-------|--------------------|--------|-----------|
| P1 | Recognition accuracy | L | Non-inferior to mean-feature LR baseline: lower CI bound of (RHAN − baseline) ≥ −1.0 pp on held-out instances | HLD | C3 |
| P2 | Object localisation | L | Mean mask IoU ≥ 0.80; 3D centre error ≤ 10% extent | HLD | C3 |
| P3 | Entity association | L | Accuracy ≥ 95% vs hard negatives; ECE ≤ 0.03; new-entity AUC ≥ 0.95 | HLD | C3 |
| P4 | Multiview consistency | L | Cross-view posterior agreement (JS divergence) ≤ baseline (CI) | HLD | C3 |
| P5 | Replay of perception outputs | S | Bitwise on cached tokens; ≤1e-5 relative on GPU | AUD | C2 |

### 3.2 Evidence intelligence

| ID | Property | Class | Metric / criterion | Method | Min. level |
|----|----------|-------|--------------------|--------|-----------|
| E1 | Exact-duplicate invariance | **S** | Zero posterior difference under insertion/removal of exact duplicates (10⁵ cases) | PBT | C2 |
| E2 | Near-duplicate handling | L | Detection AUC ≥ 0.97 for certified near-dups; $\lvert\Delta\log p\rvert\le0.05$ nats when certified | CON | C3 (constructed) |
| E3 | Dependence estimation | L | Synthetic: shared-source F1 ≥ 0.9, $\rho$ MAE ≤ 0.1. Real: held-out NLL better than $\rho\equiv0$ and $\rho\equiv1$ (CI excludes 0) | SYN + HLD | C3 |
| E4 | Complementary information | L | ≥ 30% KL reduction to teacher on synergy sets vs DeepSets; no degradation elsewhere (non-inferior, margin 1%) | SYN/TCH | C3 |
| E5 | Reliability estimation | L | Incremental AUC over confidence ≥ 0.05 (CI>0); quality MAE ≤ 0.1; trust calibration ECE ≤ 0.05 | CON/HLD | C3 |
| E6 | Contradiction handling | L+S | Detection AUC ≥ 0.95 @5% FAR; explanation accuracy ≥ 80%; **[S]** CONTESTED ⇒ ≥ 2 branches (100%) | CON/PBT | C3 / C2 |
| E7 | Evidence provenance and accounting | S | Citation coverage 100%; leave-out recomputation matches | AUD | C2 |
| E8 | Verified-untrusted invariance | **S** (conditional) | Zero change under certified conditions; uncertified ⇒ no gate (tested for all failures P1–P4) | PBT | C2 |
| E9 | Misleading-evidence resistance | L | With ≥ 1 misleading cluster of size ≤ 30% of items, accuracy drop ≤ half of the baseline's drop (CI) | SYN/CON | C3 |
| E10 | Permutation invariance (static) | **S** | Bitwise equality across orderings | PBT | C2 |

### 3.3 Belief intelligence

| ID | Property | Class | Metric / criterion | Method | Min. level |
|----|----------|-------|--------------------|--------|-----------|
| B1 | Posterior quality (valid reference only) | L | Mean KL to exact reference ≤ 50% of DeepSets baseline (synthetic) | SYN | C3 (synthetic) |
| B2 | Teacher agreement (real data) | L | KL to teacher ≤ baseline (CI); reported as *teacher-relative* | TCH | C3 (teacher-relative) |
| B3 | Belief revision | L+S | Revision causes recorded 100% **[S]**; revise/strengthen/weaken correct vs reference direction ≥ 95% | SYN/AUD | C3 / C2 |
| B4 | Uncertainty calibration | L | ECE ≤ 0.03 in-dist; ≤ 0.08 under pre-declared shift (reported, not hidden); conformal coverage within ±2 pp (exchangeable) | HLD | C3 / C4 |
| B5 | Abstention | L | AURC ≤ baseline (CI) and strictly better on dependence/conflict-heavy subsets (CI>0); reason-code accuracy ≥ 95% | HLD/CON | C3 |
| B6 | Conflict preservation | **S** | No averaging: CONTESTED retains branches (see E6) | PBT | C2 |
| B7 | Retraction correctness | **S** | Retract ≡ never-seen | PBT | C2 |
| B8 | Non-monotone confidence | L | Conflict injection lowers strength in ≥ 95% | CON | C3 |
| B9 | Null-evidence preservation | **S** | Beliefs bitwise unchanged | PBT | C2 |
| B10 | Open-set (unknown category) | L | Category-held-out AUROC ≥ 0.85 | HLD | C3 |

### 3.4 World modelling

| ID | Property | Class | Metric / criterion | Method | Min. level |
|----|----------|-------|--------------------|--------|-----------|
| W1 | Entity persistence | L | ID-switch ≤ 2%; occlusion re-ID ≥ 90% | SIM | C3 (sim) |
| W2 | Relationship consistency | L | Edge F1 ≥ 0.8; temporal consistency ≥ 95%; edge ECE ≤ 0.05 | SIM | C3 (sim) |
| W3 | State prediction | L | NLL better than persistence & non-relational baselines (CI) at H=1,4 | SIM + CO3D (viewpoint) | C3 |
| W4 | Prediction uncertainty | L | 90% interval coverage in [87,93]% (H=1), [85,95]% (H≤8) | SIM/HLD | C3 |
| W5 | Revision after unexpected observations | L | Surprise AUC ≥ 0.9; belief revised within ≤ 2 epochs | SIM | C3 (sim) |
| W6 | Observed/predicted separation | **S** | Zero PREDICTED/HYPOTHETICAL cells enter evidence | PBT | C2 |
| W7 | Counterfactual refusal | **S** | L0 queries return UNIDENTIFIED (100%) | PBT | C2 |
| W8 | Counterfactual accuracy | L | Within calibrated intervals vs simulator SCM (coverage ≥ 85%) | SIM | C3 (sim) |

### 3.5 Adaptation

| ID | Property | Class | Metric / criterion | Method | Min. level |
|----|----------|-------|--------------------|--------|-----------|
| A1 | Active observation selection | L | Same risk with ≥ 25% fewer acquisitions than random, ≥ 10% fewer than best heuristic (CI) | HLD (retrieval env) / SIM | C3 |
| A2 | Value of additional information | L | Realised/predicted gain ratio ∈ [0.7,1.4]; Spearman ≥ 0.5 | HLD | C3 |
| A3 | Adaptive computation | L | ≥ 40% FLOP reduction vs always-T3 at ≤ 0.5 pp loss; zero regressions on HIGH/CRITICAL | HLD | C3 |
| A4 | Resource efficiency | L | Latency targets per tier met at p95; budget respected 100% | OPS/HLD | C3 / C5 |
| A5 | Safety constraints | **S** | No hard-constraint violation in 10⁶ simulated actions | SIM/PBT | C2 |
| A6 | Calibration under adaptive policy | L | ECE ≤ 0.04 | HLD | C3 |

### 3.6 Generalisation

| ID | Property | Class | Metric / criterion | Method | Min. level |
|----|----------|-------|--------------------|--------|-----------|
| G1 | Unseen sequences | L | All P/E/B criteria on held-out sequences | HLD | C3 |
| G2 | Unseen objects (instance-held-out, identifiers support) | L | Association and recognition criteria hold; degradation ≤ 2 pp vs seen instances | HLD | C4 |
| G3 | Unseen categories | L | B10; open-set behaviour; no confident misclassification above risk bound | HLD | C4 |
| G4 | Different visual domains | L | ≥ 2 pre-declared domain shifts: accuracy degradation reported with CI; ECE ≤ 0.08; manifest flags `UNVALIDATED_UNDER_SHIFT` otherwise | HLD | C4 |
| G5 | Different modalities | L | F1–F5 (file 22) | HLD | C4 |
| G6 | Unfamiliar evidence combinations | L | Cluster-size/duplicate-rate/misleading-fraction beyond training range: non-inferior to baseline (margin 1 pp), invariances intact | SYN/CON | C3 |

## 4. Structural vs. learned verification summary

```mermaid
flowchart LR
  subgraph S["Structural (exact verification)"]
    S1["PBT: E1, E8, E10, B6, B7, B9, W6, W7, A5"]
    S2["AUD: E7, P5, replay"]
  end
  subgraph L["Learned (statistical verification)"]
    L1["HLD: P1-P4, E3-E5, B2-B5, B10, A1-A4, G1-G6"]
    L2["SYN or SIM: B1, E9, W1-W5, W8"]
    L3["CON or TCH: E2, E6, E4, B8"]
  end
  S --> GATE["Release gate: all structural pass"]
  L --> GATE2["Capability manifest: claim levels per capability"]
```

A release **cannot** ship with a failing structural criterion. A failing learned criterion disables the corresponding learned component (fallback active) and lowers the manifest claim.

## 5. Statistical protocol
* Preregistration: primary metrics, thresholds, splits, analysis code hash fixed *before* the locked-test run; one confirmatory run per claim.
* Unit of resampling: **sequence**, clustered by object id; ≥ 10,000 bootstrap replicates; CIs reported for every primary comparison.
* Non-inferiority margins as declared; superiority only when CI excludes zero.
* Multiple primaries are controlled by Holm correction; exploratory results are labelled.
* Negative and null results are reported at the same prominence as positive ones (Stage 1C precedent).
* **Prohibitions:** no use of exposed test sets for new confirmatory claims; no tuning on `LOCKED_TEST`; Stage 1D M2 results not used confirmatorily; natural and perturbed reference-confusing observations analysed separately.

## 6. Stress and red-team suites (continuous)
Adversarial duplicates (re-encoded), metadata spoofing, fake `VERIFIED` claims without signatures, single-source flooding, swapped-instance views, extreme occlusion, clock skew, modality dropout, corrupted tokens, replay attacks on the ingest queue. Each suite has expected behaviours (e.g., spoofed verification ⇒ `SELF_REPORTED`, no gate).
