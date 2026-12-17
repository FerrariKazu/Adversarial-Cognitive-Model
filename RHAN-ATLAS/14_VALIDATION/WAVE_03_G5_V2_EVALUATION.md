# Wave 3 G5 Evaluation Contract — v2 (DRAFT)

**Status:** DRAFT — **G5 NOT RUN** · **Contract:** `g5-eval-v2` (successor to `g5-eval-v1`) ·
**Threshold proposal:** `g5-threshold-proposal-v1` (inherited, unchanged) · **Date:** 2026-11-27
**Predecessor:** `WAVE_03_G5_EVALUATION.md` (`g5-eval-v1`), `ADR_016_G5_SCOPE_RECONCILIATION.md`
**ADR-016 status:** PROPOSED (partially approved: D-02, D-03, D-04, D-05, D-06, D-07, D-08, D-09, D-12, D-13, D-15 approved; D-01, D-10, D-11, D-14 pending)
**Guardrails:** G5 NOT RUN · G4 FAIL · U-01 OPEN · Wave 4 blocked · no commit · no training · no data acquisition · no holdout opened

This contract is a **draft successor** to `g5-eval-v1`. It narrows G5-v2 to the two
capabilities authorized by archived v0.4 §24 and ADR-016 D-0/D-2a/D-0a:

1. Visual localization through AP50 (baseline-relative gate).
2. Reliability/calibration of the detection factor (objectness) only.

No frozen threshold is relaxed or removed. Deferred capabilities retain their
appropriate deferred or separately assigned acceptance requirements. All 16
architectural ambitions are retained (reconciliation §10).

---

## 1. Requirements inherited from v1 (unchanged)

- Implementation identity, preprocessing, ontology, sequence unit, calibration-fit
  rule, metrics, baseline list, uncertainty method, test-exclusion rule (v1 §1, §8).
- Backbone DINOv2 ViT-B/14, checkpoint SHA-256, preprocess `preprocess-v1-518-rgb-imagenet`,
  encoder version `wave3-visual-encoder-v1`, ontology `visual-ontology-v1`.
- Dataset: CO3D v2, Stage 1B manifest (767 records, SHA-256 `78d31aad…77b5f14`),
  sequence-disjoint splits, 0 overlap; test partition excluded from Wave 3.
- Frozen source targets: AP50 ≥ 0.70 **or** preregistered baseline-relative gate;
  ECE ≤ 0.05; Brier better than prior-only.
- Calibration fit on validation only; freeze artifact bytes/SHA-256 before test
  access; evaluate once on held-out sequence split; no refitting.
- Sampling unit: sequence, not frame; 95% percentile bootstrap from 1,000
  sequence-level resamples; paired sequence bootstrap for baseline differences.
- Forge 1 pp estimate (≈1,300) REPORTED/UNVERIFIED; ADR-014 discipline applies.
- G5 status: NOT RUN. No held-out detection or factor evaluation performed.

## 2. G5-v2 scope (normative)

**In scope (pass criteria):**

| # | Capability | Metric | Threshold |
|---|---|---|---|
| 1 | Visual localization | AP50 (baseline-relative gate) | Preregistered: lower 95% CI of ΔAP50 > M = +0.10 (owner-approved, frozen only in preregistration artifact before test access) |
| 2 | Detection-factor reliability | ECE (15 bins) | ≤ 0.05 |
| 3 | Detection-factor reliability | Brier | Strictly better than prior-only reference (95% CI of difference excluding zero) |

**Excluded from G5-v2 pass criteria (retain deferred/separate acceptance):**

| Capability | Status / assigned gate | Justification |
|---|---|---|
| Mask IoU | Diagnostic only (D-3) | v0.4 §24 specifies no mask IoU threshold; 0.80 only in unregistered dossier. Reported as descriptive diagnostic; any future threshold requires separate ADR with provenance. |
| Color | Unsupported in ontology v1 (D-4) | No labels anywhere; not a source requirement. Reported as uncalibrated. |
| Real visibility | Synthetic-only (D-5) | No 4-class ground truth. Reported as synthetic-only. |
| Entity existence / detection-probability | Deferred (D-6) | Ontology prohibits compiling `entity_present` without existence model; no labels/model. Objectness ≠ existence. |
| Entity association (IDF1) | Deferred to G6/G7 or dedicated visual-association gate (D-7) | CO3D has no instance IDs; single object per sequence. |
| Multiview geometry | Conditional candidate (D-8) | Pose only for banana (378 frames); requires banana admission (D-01) + preregistered gate. |
| Known-reference-posterior KL | G4 scope (D-17) | Synthetic exact-reference metric; not extrapolated to ordinary images. |
| Box/mask/geometry calibration (continuous) | Not in G5-v2 pass criteria | Requires continuous (Gaussian NLL/coverage) calibration code (C-09) and box/mask supervision; remains `UNCALIBRATED_CONTINUOUS`. |

All 16 architectural ambitions are retained; none is dropped, reduced, or marked
complete (reconciliation §10).

---

## 3. Phase 2 — AP50 evaluation semantics (frozen specification)

### 3.1 Primary comparator

- **Primary comparator:** deterministic, image-independent **prior-only detector**
  (v1 §6 "Detection-only baseline for objectness and box localization"), reporting
  AP50 on the held-out population. Deterministic, reproducible, independent of
  training stochasticity; matches "prior-only reference" wording of source target.
- **Optional negative control (non-gating):** **untrained detector** — backbone
  frozen, detection head randomly initialized (or left untrained), reporting AP50
  on the same held-out population. Reported to show the candidate exceeds a
  non-degenerate but uninformative detector. Does not gate the pass.

The preregistration must specify, for whichever comparator is primary:
(i) checkpoint or algorithm (code hash + weights hash, or deterministic algorithm
spec); (ii) exact outputs (box coordinates, objectness score, category);
(iii) preprocessing version (`preprocess-v1-518-rgb-imagenet`); (iv) matching
procedure (IoU 0.50, one-to-one, same category, per §3.3); (v) evaluation
configuration (confidence handling, NMS, score thresholding, AP computation library
and version). Both comparators, if reported, evaluated on identical held-out
population and preprocessing so Δ is comparable. The baseline is not a
human-level or external-benchmark reference.

### 3.2 Metric and comparison direction

- Metric: AP50 on the constructed single-object detection domain
  (IoU ≥ 0.50, one-to-one matching per §3.3).
- Direction: **superiority** (higher AP50), not non-inferiority. The source
  target is AP50 ≥ 0.70 and the constructed domain is degraded; non-inferiority
  would allow a result below the source target to pass.
- Let Δ = AP50_candidate − AP50_comparator on the held-out population.
- **Pass requires the lower bound of the 95% paired sequence-level bootstrap CI
  for Δ to exceed the margin M (Δ_L > M).** A point estimate alone is
  insufficient (v1 §7).

### 3.3 One-to-one matching protocol

- Greedy matching by IoU descending between predicted boxes and ground-truth
  boxes, restricted to the same category, IoU threshold 0.50.
- A predicted box matches at most one ground-truth box and vice versa.
- Predictions are not pre-filtered by a confidence floor before matching; the
  full ranked list is used so ECE reflects stated confidence.
- Duplicate predictions matched to an already-matched ground truth are treated as
  false positives.

### 3.4 Ground truth and preprocessing

- Ground-truth boxes are derived from mask PNGs (mask→bbox, threshold-based) on
  the constructed single-object detection domain. CO3D has no native detection
  label or bounding box.
- Category supervision requires a valid mask link (closure proposal §3.1); no
  sequence-level category supervision without a mask link (D-15 preserved).
- Preprocessing: `preprocess-v1-518-rgb-imagenet` (resize 518×518, RGB,
  ImageNet mean/std, no implicit EXIF transpose).

### 3.5 Duplicate-proposal handling

- Duplicate proposals (predictions matched to an already-matched ground truth)
  are treated as false positives in both AP50 and calibration.

### 3.6 Sequence-level evaluation and paired bootstrap

- Sampling unit: sequence, not frame (v1 §7).
- Paired design: same held-out sequences evaluated under candidate and comparator;
  difference computed per sequence.
- Interval: 95% percentile bootstrap over 1,000 paired sequence-level resamples,
  reporting CI for Δ. Holm correction not applied at gate level (unverified
  dossier-level procedure); multiple comparisons across ablations reported with
  uncorrected intervals and labeled as such.
- Strata with too few sequences reported as underpowered, not pooled at frame
  level.

### 3.7 Margin M

- M = minimum practically meaningful improvement over comparator.
- **Owner-approved value: M = +0.10 AP50 (absolute)** (D-02, 2026-11-27).
- Justification: source target AP50 ≥ 0.70 is 0.20 above a random single-object
  baseline expected near 0.50; requiring at least half of that gap (0.10)
  prevents a pass on noise while remaining achievable in principle on the
  constructed domain.
- The +0.10 value is not derived from data. A pilot may inform margin/sample
  size as exploratory input only; the confirmatory margin must be the frozen
  preregistered value.
- **Status:** approved but not yet frozen. Must be recorded (with justification)
  in the preregistration artifact before test access. Post-hoc margin changes
  prohibited. If a different M is desired, a new preregistration must be frozen
  before any test access.

### 3.8 Confirmatory sample size

- No frozen sample size exists. Forge estimate (≈1,300 independent source
  sequences for 1 pp margin) is REPORTED/UNVERIFIED (ADR-014) and is not adopted.
- ADR-014 planning discipline applies: independent source sequence as sampling
  unit; predeclared margin; freeze calculation before confirmatory experiment.
- Pilot (exploratory): on exposed Stage 1B/1C partition (or bounded development
  subset) to estimate sequence-level variance of Δ and comparator AP50. Pilot
  results labeled exploratory; may not freeze sample size, select models, or claim
  a pass.
- Confirmatory requirement: frozen power calculation supplying every ADR-014
  input (significance level, target power, true difference under alternative,
  sequence-level variance/discordance, paired design, test procedure, allocation,
  clustering adjustment, exclusion rule, equation and version) before holdout
  opened. Until that calculation exists, required sample size is **unresolved**
  and the gate cannot be claimed adequately powered (D-09).
- **Unresolved owner decision:** confirmatory sample size (D-09). Not invented.

### 3.9 Preregistration artifact and freeze requirements

1. A single preregistration record (analogous to `stage1d_preregistration_v1`)
   must be created and hashed before any test access, containing: comparator
   definition and code hash; metric definition; matching protocol (IoU 0.50);
   margin M (frozen value); uncertainty method and resample count (1,000);
   sample-size calculation with all ADR-014 inputs; holdout population definition
   and construction rule; exclusion list of exposed sequences; artifact hashes
   (checkpoint, ontology version, preprocessing version).
2. The record's SHA-256 is recorded in the manifest and treated as immutable.
   No refitting, threshold adjustment, or margin change after opening test
   (v1 §5).
3. The baseline-relative gate is reported as a paired comparison on the untouched
   holdout only. Describing an exposed partition as a fresh holdout is prohibited
   (D-10).

### 3.10 Unresolved owner decision (statistical pass condition)

ADR-016 does not settle whether the gate requires (a) lower confidence bound of
ΔAP50 ≥ +0.10, or (b) estimated ΔAP50 ≥ +0.10 with a separate superiority test.
**Recorded as owner decision:** this ADR-016/v2 adopts interpretation (a) — the
lower bound of the 95% paired bootstrap CI for Δ must exceed M (Δ_L > M). This
is the stricter, conservative reading and matches v1 §7 ("A component is not
credited from a point estimate without an uncertainty interval"). If the owner
prefers (b), it must be recorded as an explicit decision before preregistration
freeze; no silent interpretation.

---

## 4. Phase 3 — Detection calibration semantics (frozen specification)

Calibration applies exclusively to the detection/objectness factor. No other
factor (category, color, visibility, existence, geometry) is calibrated or
reported as a calibrated G5-v2 result.

### 4.1 Prediction score

- The calibrated score is the objectness logit/probability emitted by the
  objectness head (defined in `visual-ontology-v1` and `rhan_atlas/perception/heads.py`)
  for a candidate detection on a held-out frame. Calibration applied to this score
  only; not to category/color/visibility logits or any derived composite.

### 4.2 Binary detection-correctness target

- For each candidate detection, binary target is 1 if the detection is a true
  positive under the detection matching protocol (predicted box matches a
  ground-truth box of the same category at IoU ≥ 0.50), and 0 otherwise (false
  positive). Derived from mask-derived box targets of the constructed
  single-object detection domain; not an existence label.

### 4.3 IoU ≥ 0.50 matching / one-to-one

- One-to-one greedy matching by IoU descending between predicted boxes and
  ground-truth boxes, restricted to the same category, IoU threshold 0.50.
  Predicted box matches at most one ground-truth box and vice versa.

### 4.4 False-positive and duplicate-proposal treatment

- False positive (prediction with no matched ground truth): included in the
  calibration population with target 0 and the predicted score. This is where
  over-confidence is measured.
- Duplicate predictions matched to the same ground truth after the first: treated
  as false positives (target 0).

### 4.5 Missed-ground-truth treatment

- Missed detection (ground-truth box with no matching prediction): **not**
  inserted as a synthetic row with score 0 / target 1, because that would
  conflate detection confidence with existence. Reported separately as a
  detection-recall statistic and contributes to AP50. Calibration computed only
  over emitted predictions. Operational form of the non-conflation rule (D-6).

### 4.6 Evaluation population

- Held-out, sequence-disjoint, untouched population (D-10; not the exposed
  Stage 1B/1C partition). Calibration artifacts fitted on validation split only
  (v1 §5) and evaluated once on this population. Sequence is the sampling unit;
  frames within a sequence are not independent.

### 4.7 ECE calculation

- 15 equal-width bins over [0,1]. For each bin: |accuracy − confidence| weighted
  by bin count / total. Confidence = objectness score. Accuracy = (prediction is
  TP). Report all 15 bins. ECE ≤ 0.05 required.

### 4.8 Brier calculation

- Binary Brier: mean((score − target)²) over emitted candidates.

### 4.9 Prior-only Brier baseline

- Prior-only reference is the marginal detection rate (fraction of candidate
  slots that are true positives) on the validation split, expressed as a
  constant probability for every candidate.
- Brier and NLL of this constant computed on the held-out population and compared
  against the model's calibrated scores.
- "Better than prior-only" requires the model's Brier (and, where reported, NLL)
  to be strictly lower with a 95% sequence-level bootstrap interval for the
  difference excluding zero.
- The prior is estimated on validation (or another non-test source) without test
  leakage. The prior-only baseline uses the same evaluation population.

### 4.10 Sequence-level aggregation

- Per-sequence calibration metrics (ECE, Brier, NLL) computed from the pooled
  predictions of that sequence, then aggregated across sequences by unweighted
  mean of per-sequence values (each sequence counts once).
- Bootstrap uncertainty at the sequence level (1,000 resamples). A stratum with
  too few sequences reported as underpowered, not pooled at frame level.

### 4.11 Non-extension rule

- Objectness is detection confidence, not entity existence. A missed detection is
  not `entity_present = 0` without a calibrated detection-probability and
  visibility model. A detection score, however well calibrated, does not by
  itself constitute an existence probability.
- G5-v2 calibration claims do not extend to category, color, visibility, or
  existence factors. ECE/Brier/NLL for those factors, if ever reported, require
  their own supervision sources and their own ADRs and are not part of G5-v2 pass
  criteria.

### 4.12 Calibration fitting

- Fit perception heads on train sequences only.
- Fit each calibration artifact on validation sequences only. Record head, method,
  parameters, fit split, dataset-manifest hash, checkpoint hash, ontology version,
  calibration version, class vocabulary.
- Freeze calibration artifact bytes and SHA-256 before test access.
- Evaluate once on the held-out sequence split. No refitting or threshold
  adjustment after opening test.
- Calibration fitting uses validation data; final metrics use the untouched
  held-out population.

---

## 5. Phase 4 — Implementation prerequisites

### 5.1 Status (audited)

Existing code: `rhan_atlas/perception/` (heads, ontology, calibration, factor
compiler, encoder). No detection/box/mask metric implementation existed. No
preregistration record. No result serialization for G5.

### 5.2 Implemented prerequisites (without training, unauthorized acquisition, or confirmatory test access)

Implemented in `rhan_atlas/evaluation/` (synthetic-testable; no confirmatory claims):

- `detection.py`: `Box`, `DetectionCandidate`, `GroundTruth`, `MatchResult`,
  `match_detections` (IoU-descending, one-to-one), `ap50`, `sequence_ap50`,
  `estimate_prior`.
- `detection_calibration.py`: `binary_ece`, `binary_brier`, `binary_nll`,
  `detection_calibration_labels`, `evaluate_detection_calibration`
  (sequence-level aggregation), `fit_objectness_calibration`.
- `bootstrap.py`: `paired_sequence_bootstrap` (sequence-level, paired).
- `preregistration.py`: `PreregistrationRecord` (validation + freeze + hashing).
- `result_serialization.py`: `G5EvaluationResult`, `serialize_result`.
- Compatibility shim: `rhan_atlas/perception/detection_evaluation.py`.
- Synthetic tests: `tests/test_rhan_atlas_g5_v2_evaluation.py` (13 tests, all pass).

### 5.3 Not implemented (and not required for G5-v2 scope)

- Continuous (Gaussian NLL/coverage) calibration code: **not implemented**. D-12
  requires it before any box/mask/geometry calibration claim, but G5-v2 does not
  include box/mask/geometry in pass criteria. Deferred until an approved
  requirement needs it.
- Mask IoU metric: not a pass criterion (diagnostic only); not implemented as a
  gating metric. May be added later as a descriptive diagnostic.

### 5.4 Synthetic-only guardrail

Synthetic tests establish evaluator correctness only and are never reported as
G5 evidence. No synthetic result is presented as a G5 result.

---

## 6. Phase 5 — External dependencies (blocker register)

See `WAVE_03_G5_EXTERNAL_BLOCKERS.md`. Summary:

| Blocker | Status | Required for |
|---|---|---|
| Banana admission (manifest + authorization + training-approval supersession) | Pending (D-01) | Multiview geometry candidate; box/mask supervision |
| Head-training authorization | Pending (D-10) | Any trained head |
| Annotation acquisition (mask PNGs) | Not acquired | Category/detection/box/mask supervision |
| Confirmatory holdout source | Not constructed | Any confirmatory claim |
| Sample-size / power calculation (ADR-014 inputs) | REPORTED/UNVERIFIED | Confirmatory power |
| Supervisor/institutional approvals (D-01, D-10, D-11, D-14) | Pending | Data use, training, acquisition, holdout |
| Amendments 1.2/1.3 (U-01) | Missing | Source-authority closure |

A manifest does not establish permission. A frozen model does not turn an exposed
test partition into a fresh holdout. The Stage 1B/1C test partition (30 sequences,
185 frames) is exposed and supports exploratory/descriptive analysis only.

---

## 7. Phase 6 — Verification and reporting

### 7.1 G5-v2 draft

- Contract id: `g5-eval-v2` (this document). Scope: detection (baseline-relative
  AP50) + detection-factor calibration (ECE/Brier). All deferrals documented with
  justification.

### 7.2 Requirements inherited from v1

- Listed in §1. No frozen threshold relaxed or removed.

### 7.3 Approved ADR-016 decisions reflected

- D-02 (baseline-relative gate, M = +0.10), D-03 (mask IoU dropped), D-04 (color
  unsupported), D-05 (visibility synthetic-only), D-06 (existence deferred,
  non-conflation), D-07 (association deferred), D-08 (multiview conditional),
  D-09 (ADR-014 discipline), D-12 (COCO/Argoverse out), D-13 (dossier citations
  removed), D-15 (mask-link preserved).

### 7.4 Unresolved owner decisions

- D-01 (banana admission), D-10 (head-training authorization), D-11 (uCO3D),
  D-14 (confirmatory holdout source) — supervisor/institutional.
- Margin M approved but not yet frozen in preregistration artifact.
- Confirmatory sample size unresolved pending ADR-014 inputs.
- Statistical pass condition recorded as interpretation (a) (lower CI bound > M);
  owner may override before freeze.

### 7.5 Implementation prerequisites completed

- Listed in §5.2. All synthetic tests pass (13/13). No training, no data
  acquisition, no holdout opened.

### 7.6 Synthetic evaluator tests

- `tests/test_rhan_atlas_g5_v2_evaluation.py`: 13 tests covering box IoU,
  matching/dedup, missed-GT exclusion, AP50, sequence AP50, binary metrics,
  detection calibration, objectness calibration fit (validation-only), paired
  bootstrap, preregistration freeze, result serialization, non-conflation.

### 7.7 External authorization blockers

- Listed in §6 and `WAVE_03_G5_EXTERNAL_BLOCKERS.md`.

### 7.8 Dataset and holdout status

- Stage 1B manifest 767 records (apple+bottle), sequence-disjoint, 0 overlap.
- Stage 1B/1C test partition (30 sequences, 185 frames) exposed: exploratory only.
- No untouched holdout constructed. No confirmatory claim possible.

### 7.9 Status

- **G5: NOT RUN.** No model trained, no calibration artifact fitted, no frozen
  threshold, no untouched holdout, no detection evaluator on real data, no metric
  claim. This document defines scope and infrastructure only.
- ADR-016 remains PROPOSED.
- U-01 remains OPEN.
- Wave 4 remains blocked on G3 PASS, G4 PASS, G5 PASS.
- No commit made.

---

## Provenance

- Predecessor: `WAVE_03_G5_EVALUATION.md` (`g5-eval-v1`).
- ADR: `16_ARCHITECTURE_DECISIONS/ADR_016_G5_SCOPE_RECONCILIATION.md`.
- Reconciliation: `WAVE_03_G5_SCOPE_RECONCILIATION.md`.
- Pre-approval audit: `WAVE_03_G5_ADR016_PREAPPROVAL_AUDIT.md`.
- Archived authority: v0.4 §24 (byte-verified); U-01 OPEN.