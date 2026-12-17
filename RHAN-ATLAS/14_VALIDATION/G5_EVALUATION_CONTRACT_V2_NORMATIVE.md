# G5-v2 Evaluation Contract — Normative (2026-11-28)

**Contract id:** `g5-eval-v2` · **Normative revision:** `g5-eval-v2-normative-2026-11-28` ·
**Status:** NORMATIVE SEMANTICS · **G5 NOT RUN** · **G4 FAIL (unchanged)** · **U-01 OPEN** ·
**Wave 4 BLOCKED** · **ADR-016 PROPOSED (unchanged)** · **Nothing frozen** · **No commit**

**Transcription of:** `G5_OWNER_DECISION_RECORD_2026-11-28.md` (S-01…S-11 APPROVED; R-01…R-04
accepted at owner level), `G5_V2_EVALUATION_SEMANTICS_DECISIONS.md`, `G5_AGGREGATION_ESTIMAND_RECONCILIATION.md`,
`G5_CRITICAL_PATH_RECONCILIATION.md`, `G5_D14_SOURCE_INDEPENDENCE_ASSESSMENT.md`, the implemented
evaluator in `rhan_atlas/evaluation/`, and `rhan_atlas/inference/provenance.py` (F-10 status A.1).

**Scope:** detection (baseline-relative AP50) + detection-factor calibration (ECE, Brier). All other
capabilities retain their deferred or separate acceptance requirements; no threshold is relaxed or
removed. This document is normative for the evaluation semantics. It does not grant data use, training
authorization, holdout construction, or evaluation execution, and it does not change any acceptance
threshold, estimand, or owner decision. A frozen preregistration artifact is still required before any
test access (§7).

---

## 0. Decision register

| ID | Subject | Decision | Normative section |
|---|---|---|---|
| S-01 | AP integration convention | VOC 2010+ all-point | §3.1 |
| S-02 | Primary estimand / aggregation | Category-balanced macro of per-sequence AP50, strict | §3.3 |
| S-03 | Empty GT, empty sequences, empty populations | Strict policy (empty frame retained; GT-free sequence excluded; empty population is an error) | §3.2, §3.3 |
| S-04 | Deterministic matching | Confidence-group maximum-cardinality, total-IoU, canonical-ID tie-break | §3.4 |
| S-05 | Candidate population | All 64 genuine emitted queries per frame; no threshold, no NMS | §2.3 |
| S-06 | Calibration failure semantics | Fail-closed (missing record, non-64 count, GT-free sequence, empty population) | §5.2 |
| S-07 | ECE acceptance | Point ≤ 0.05 plus mandatory one-sided 95% upper bound, reported | §5.4 |
| S-08 | Brier acceptance | ΔBrier = Brier_RHAN − Brier_prior; two-sided 95% interval, upper < 0 | §5.5 |
| S-09 | AP50 acceptance rule | Rule A: one-sided 95% LCB of paired ΔAP50 > M = +0.10 | §4 |
| S-10 | Sample size / power | Option A: no frozen n now; pilot then frozen calculation | §6 |
| S-11 | Frame identity / manifest / referential integrity | Mandatory (sequence_id, frame_id); authoritative frame manifest; fail-closed checks | §2.1, §2.2 |

R-01…R-04 are accepted at owner level (2026-11-28) and remain to be transcribed into the
authorization registry with approver identity and date (administrative step).

---

## 1. Requirements inherited from v1 (unchanged)

Backbone DINOv2 ViT-B/14; checkpoint SHA-256; preprocess `preprocess-v1-518-rgb-imagenet`; encoder
version `wave3-visual-encoder-v1`; ontology `visual-ontology-v1`; CO3D v2 Stage 1B manifest (767 records,
SHA-256 `78d31aad…77b5f14`); sequence-disjoint splits; test partition excluded from Wave 3; frozen
source targets AP50 ≥ 0.70 **or** preregistered baseline-relative gate; ECE ≤ 0.05; Brier better than
prior-only; calibration fit on validation only; freeze artifact bytes/SHA-256 before test access;
evaluate once on the held-out sequence split; no refitting; sampling unit: sequence, not frame;
95% percentile bootstrap, 1,000 sequence-level resamples; paired sequence bootstrap for baseline
differences. Forge 1 pp estimate (≈1,300) REPORTED/UNVERIFIED; ADR-014 discipline applies.
G5 remains NOT RUN.

---

## 2. Frame identity, manifest and referential integrity (S-11, S-05, F-10)

### 2.1 Frame identity (S-11)

1. Every candidate and every ground-truth box carries a non-null `(sequence_id, frame_id)` pair; a
   missing `frame_id` raises `ValueError`. The sequence-only pooling fallback is withdrawn.
2. The evaluated frame population is defined by an **authoritative frame manifest** whose content hash
   is recorded in the preregistration and in the result artifact.
3. Referential-integrity checks run before evaluation: every candidate frame and every GT frame
   resolves to exactly one manifest entry; duplicate manifest entries are rejected; a manifest frame
   with no evaluated record, or an evaluated record with no manifest frame, is an error; sequence and
   frame identifiers must agree with the manifest pairing.
4. Per-frame candidate counts (S-05) and per-sequence frame counts are checked against the manifest.
5. The result artifact records the manifest hash and the per-frame `(sequence_id, frame_id)` keys.

### 2.2 Frame manifest schema

`FrameManifest` records `(sequence_id, frame_id, has_ground_truth)` including explicit empty frames;
uses the project canonical JSON/SHA-256 convention; duplicate frame identifiers are rejected.

### 2.3 Candidate population and output contract (S-05)

All **64 genuine emitted queries per frame** are evaluated. No confidence threshold and no NMS may be
applied before primary AP or primary calibration. The per-frame candidate count is verified against
the contract (exactly 64) for every frame. The candidate and the comparator are evaluated on the same
population under the same output contract. A high-confidence slice may be reported as a labelled
diagnostic only and never as the gate.

Comparator compatibility is an explicit prerequisite: the comparator must produce the same per-frame
candidate population contract (64 candidates per frame, same fields, same frame identity), or the
comparison is not run. If the comparator cannot meet the contract, that is a design blocker to be
resolved before training, not a reason to filter the candidate's output.

### 2.4 Sixty-four-query provenance (F-10)

Candidates must be traceable to authoritative `(sequence_id, frame_id)` and to a unique slot 0–63,
and to a content-addressed raw artifact. The verifier in `rhan_atlas/inference/provenance.py` enforces:

* exactly 64 slots per frame, each used once, never duplicated, omitted, fabricated or moved between
  frames;
* raw artifact bytes hash to the declared SHA-256 under the canonical NPZ encoder, with the documented
  dtype and shape (`objectness_logits <f4 (64,)`, `boxes <f4 (64,4)` normalized `x1,y1,x2,y2`,
  `category_logits <f4 (64,C)`, `query_slots <i2 (64,)` literal 0..63);
* decoder `rhan-query-decoder/v1`: `score = sigmoid(objectness_logits[i])`, raw box,
  `category = category_names[argmax(category_logits[i])]`;
* frozen checkpoint hash, inference implementation hash, canonical config hash, ordered category names
  and decoder version agree between the candidate, the frame record and the run specification.

The production emission path (`rhan_atlas/inference/emission.py`) runs the real encoder forward pass
and derives candidates from the written artifacts; the verifier re-hashes them before the population
is returned. Status A.1 (genuine model emission through production code, untrained head) is
claimed; status B (frozen trained head) is not, because D-10 is ungranted. Content addressing and
reproducible derivation are not cryptographic execution attestation.

---

## 3. AP50 evaluation semantics

### 3.1 AP integration convention (S-01)

AP50 is computed with all-point interpolation: precision is made monotonically non-increasing from
the right, and area is integrated over the full recall range as Σ (Δrecall × interpolated precision).
The same implementation and convention apply to every arm. Eleven-point and 101-point values may be
reported as labelled diagnostics and do not enter any acceptance decision.

### 3.2 Empty ground truth, empty sequences, empty populations (S-03)

* **Empty frame.** A frame with no valid ground-truth box for the evaluated category that belongs to a
  sequence containing at least one frame with valid ground truth for that category. An empty frame is an
  ordinary evaluation frame; its predictions are false positives; it is retained in both the AP and
  calibration populations.
* **Entirely GT-free sequence.** A sequence in which no frame contains a valid ground-truth box for
  the evaluated category. It is excluded from the AP estimand and reported with its identifier and
  count. The confirmatory population must contain zero entirely GT-free sequences; any occurrence is
  a data-integrity failure, not a score.
* A category with no valid ground truth anywhere in the evaluated population is excluded from the
  macro and reported. An entirely empty evaluated population is an evaluation error, never AP = 0 and
  never a pass. A vacuous AP = 1.0 for "no object, no prediction" is withdrawn as a scored convention.

### 3.3 Primary estimand and aggregation (S-02)

The primary gate statistic is the **category-balanced macro of per-sequence AP50**: compute one AP50
per sequence, average within category, then average the category means with equal weight. Every
evaluated category carries equal weight regardless of its number of sequences; every evaluated
sequence carries equal weight within its category. Pooled, frame-macro and plain sequence-mean values
are diagnostics only and are never substituted for the gate statistic.

Estimand: expected AP50 for a category drawn uniformly from the evaluated category set and a sequence
drawn uniformly from that category's evaluated sequences in the confirmatory population.

Strict-form consequences: a category with no evaluable sequence is excluded from the macro and reported
by name; it is not silently averaged in as zero and not replaced by another category. A category with
no valid ground truth anywhere is excluded and reported. Unequal sequence counts and lengths are
handled by computing AP50 per sequence first; frames are never pooled across sequences before the
estimate. The category set and per-category sequence counts are fixed in the preregistration; changing
them after seeing AP50 is a recorded protocol deviation.

### 3.4 Deterministic matching (S-04)

Predictions are ranked by confidence; equal-confidence predictions are matched as a group; within a
group, matching is a deterministic one-to-one assignment:

1. Group all predictions by exact confidence score. Sort the score groups in descending score order.
   Distinct scores are never reordered relative to one another.
2. Treat each equal-score group as one threshold group. The whole group enters the precision–recall
   curve at the same threshold; the curve never splits a tied group.
3. Within a group, match one-to-one against ground-truth objects not already consumed by a
   higher-confidence group, using only pairs with IoU at or above the AP IoU threshold.
4. The assignment maximises the number of valid matches (maximum-cardinality bipartite matching).
   Among maximum-cardinality assignments, choose the one with the greatest total IoU. Remaining exact
   ties are resolved deterministically by canonical `candidate_id` ascending, then canonical
   ground-truth identifier ascending. Positional index and input order are never used.
5. A group's matches and unmatched predictions are then added to the PR curve at that group's
   threshold. Cumulative TP/FP counts update once per group.
6. Predictions below the IoU threshold against every available ground truth are false positives;
   they are not discarded.

Required invariance tests before freeze: candidate-order invariance, ground-truth-order invariance,
duplicate detections retained and matched at most one-to-one, heavily quantised confidence scores
remain one threshold group, and a property test over random permutations of a multi-group fixture.

### 3.5 Ground truth and preprocessing

Ground-truth boxes are derived from mask PNGs (mask→bbox, threshold-based) on the constructed
single-object detection domain; CO3D has no native detection label or bounding box. Category
supervision requires a valid mask link; no sequence-level category supervision without a mask link
(D-15 preserved). Preprocessing: `preprocess-v1-518-rgb-imagenet` (resize 518×518, RGB, ImageNet
mean/std, no implicit EXIF transpose). Duplicate proposals matched to an already-matched ground truth
are treated as false positives in both AP50 and calibration.

### 3.6 Sequence-level evaluation and paired bootstrap

Sampling unit: sequence, not frame. Paired design: same held-out sequences evaluated under candidate
and comparator; difference computed per sequence. Interval: 95% percentile bootstrap over 1,000
paired sequence-level resamples, reporting CI for Δ. Holm correction is not applied at gate level
(unverified dossier-level procedure); multiple comparisons across ablations are reported with
uncorrected intervals and labelled as such. Strata with too few sequences are reported as underpowered,
not pooled at frame level.

### 3.7 Margin M

M = +0.10 AP50 (absolute), owner-approved (D-02). Justification: source target AP50 ≥ 0.70 is 0.20
above a random single-object baseline expected near 0.50; requiring at least half of that gap (0.10)
prevents a pass on noise while remaining achievable in principle on the constructed domain. The value
is not derived from data. A pilot may inform margin/sample size as exploratory input only; the
confirmatory margin must be the frozen preregistered value. Status: approved but not yet frozen; must be
recorded (with justification) in the preregistration artifact before test access. Post-hoc margin
changes prohibited.

### 3.8 Comparator

Primary comparator: deterministic, image-independent prior-only detector, reporting AP50 on the
held-out population. Optional negative control (non-gating): untrained detector — backbone frozen,
detection head randomly initialized, reporting AP50 on the same held-out population. The preregistration
must specify, for whichever comparator is primary: (i) checkpoint or algorithm (code hash + weights
hash, or deterministic algorithm spec); (ii) exact outputs (box coordinates, objectness score,
category); (iii) preprocessing version; (iv) matching procedure (IoU 0.50, one-to-one, same category,
per §3.4); (v) evaluation configuration (confidence handling, NMS, score thresholding, AP computation
library and version). Both comparators, if reported, are evaluated on identical held-out population
and preprocessing so Δ is comparable. The baseline is not a human-level or external-benchmark
reference.

---

## 4. AP50 acceptance rule (S-09)

Rule A: the gate passes only if the **one-sided 95% lower confidence bound of the paired ΔAP50
exceeds +0.10** (the approved margin M, unchanged). The rule is applied to the S-02
category-balanced sequence-level estimand. The acceptance rule name is serialized in the result as
`ap50_acceptance_rule = "rule_a_lcb_gt_margin"`; an unknown or missing rule value is rejected.

Frozen interval convention: paired sequence-level bootstrap over the S-02 estimand; 1,000 resamples,
percentile method, fixed recorded seed; confidence level 0.95, one-sided; lower bound is the 5th
percentile of the bootstrap Δ distribution; same sequences and same pairing for both arms; the serialized
result records the rule name, confidence level, resample count, seed, estimand name and bound value.

Numerical conventions recorded here (S-09, F-13) — changing either is a protocol deviation:

* **PRNG:** `numpy.random.default_rng(seed)` — PCG64.
* **Draw order:** one `integers(0, n_c, size=n_c)` draw per category per replicate, categories in
  sorted order.
* **Quantile:** `numpy.percentile` default linear interpolation.
* **Resample count:** 1,000.
* **Confidence level:** 0.95, one-sided; lower bound = 5th percentile; upper bound = 95th percentile.
* **Equation version:** `g5-paired-normal-approx-v1` (or a successor recorded before use).

---

## 5. Detection calibration semantics

Calibration applies exclusively to the detection/objectness factor. No other factor (category, color,
visibility, existence, geometry) is calibrated or reported as a calibrated G5-v2 result.

### 5.1 Prediction score, target, matching, population (S-06)

The calibrated score is the objectness logit/probability emitted by the objectness head for a
candidate detection on a held-out frame. Calibration is applied to this score only. Binary target is 1
if the detection is a true positive under the detection matching protocol (predicted box matches a
ground-truth box of the same category at IoU ≥ 0.50), and 0 otherwise (false positive). False
positives, including duplicate proposals, are retained with target 0. Missed ground truth is not
inserted as a synthetic row with score 0 / target 1 (non-conflation rule, D-06); it is reported
separately as a detection-recall statistic and contributes to AP50. Calibration is computed only over
emitted predictions. Population: held-out, sequence-disjoint, untouched (D-10); artifacts fitted on
validation only; evaluated once; sequence is the sampling unit; frames within a sequence are not
independent.

### 5.2 Calibration failure semantics (S-06, fail-closed)

1. Missing sequence record or inference failure → immediate evaluation failure. The run aborts; the
   failure is recorded with the sequence identifier; no metric is reported for that run; no imputation
   or silent omission.
2. Every valid frame must have exactly 64 candidates (S-05). A frame with zero candidates, or any
   count other than 64, is an output-contract failure, not "undefined" and not an excluded
   observation.
3. A sequence with zero emitted candidates likewise violates the output contract and fails the run.
   A model may emit 64 extremely low-confidence candidates; that is valid and is evaluated. It may not
   omit predictions.
4. An entirely GT-free sequence triggers the S-03 integrity policy. In a confirmatory run it is a
   data-integrity failure and aborts evaluation. In a development/exploratory run it is reported,
   excluded from AP, and never presented as a calibration gate observation.
5. An empty frame inside an otherwise valid sequence is retained in both the AP and calibration
   populations; unmatched predictions on it are false positives. It is not excluded and does not
   trigger the GT-free sequence rule.
6. An empty population produces an error/undefined result and never a pass.

### 5.3 ECE calculation (S-07)

15 equal-width probability bins over [0, 1], last bin inclusive. For each bin:
|accuracy − confidence| weighted by bin count / total. Confidence = objectness score. Accuracy =
(prediction is TP). Report all 15 bins. ECE ≤ 0.05 required.

### 5.4 ECE acceptance (S-07)

The formal ECE gate is the **point estimate ≤ 0.05**. A **one-sided 95% upper confidence bound is
mandatory** and must be reported alongside the point estimate, together with a statement of whether the
bound is also ≤ 0.05. A point-estimate pass whose upper bound exceeds 0.05 must carry an explicit
uncertainty qualification: it may not be described as demonstrated calibration at 95% confidence.

Frozen methodology: 15 equal-width bins over [0, 1], last bin inclusive; count-weighted absolute
accuracy–confidence gap within each bin, summed to per-sequence ECE; unweighted mean of per-sequence
ECE over eligible sequences as the point estimate; one-sided 95% upper bound by sequence-level
bootstrap (percentile method, 1,000 resamples, fixed recorded seed) over the same estimand; the
eligible population is fixed by S-05/S-06 and may not be redefined when constructing the bound.

### 5.5 Brier acceptance (S-08)

ΔBrier = Brier_RHAN − Brier_prior, so negative is better. The gate requires the interval's **upper
endpoint to be strictly below zero** (equivalently, the whole two-sided 95% interval below zero). Both
arms must use identical per-sequence populations and identical per-sequence pairing. The prior-estimation
population hash is recorded in the preregistration. The point estimate and the one-sided bound are
reported as supplementary information, not as the gate.

Prior-only reference is the marginal detection rate (fraction of candidate slots that are true positives)
on the validation split, expressed as a constant probability for every candidate. Brier and NLL of this
constant are computed on the held-out population and compared against the model's calibrated scores.
"Better than prior-only" requires the model's Brier to be strictly lower with a 95% sequence-level
bootstrap interval for the difference excluding zero. The prior is estimated on validation (or another
non-test source) without test leakage.

### 5.6 Sequence-level aggregation (S-07, S-08)

Per-sequence calibration metrics (ECE, Brier, NLL) are computed from the pooled predictions of that
sequence, then aggregated across sequences by unweighted mean of per-sequence values (each sequence
counts once). Bootstrap uncertainty at the sequence level (1,000 resamples). A stratum with too few
sequences is reported as underpowered, not pooled at frame level.

### 5.7 Calibration fitting

Fit perception heads on train sequences only. Fit each calibration artifact on validation sequences
only. Record head, method, parameters, fit split, dataset-manifest hash, checkpoint hash, ontology
version, calibration version, class vocabulary. Freeze calibration artifact bytes and SHA-256 before
test access. Evaluate once on the held-out sequence split. No refitting or threshold adjustment after
opening test. Calibration fitting uses validation data; final metrics use the untouched held-out
population.

### 5.8 Non-extension rule

Objectness is detection confidence, not entity existence. A missed detection is not `entity_present = 0`
without a calibrated detection-probability and visibility model. A detection score, however well
calibrated, does not by itself constitute an existence probability. G5-v2 calibration claims do not
extend to category, color, visibility, or existence factors. ECE/Brier/NLL for those factors, if ever
reported, require their own supervision sources and their own ADRs and are not part of G5-v2 pass
criteria.

---

## 6. Sample size, power and planning inputs (S-10)

Do not freeze n now. Use an authorized development-only pilot, then a frozen calculation. Freeze the
candidate and comparator before the pilot. Estimate the paired sequence-level AP50 variance. Use the
approved S-02 estimand and S-09 Rule A. Record all planning inputs and the resulting calculation.
Never use holdout results for sample-size planning. If the available sealed pool cannot support the
calculated n, report the achievable MDE or obtain a separately authorized source — do not reduce the
margin, change the rule, or recycle holdout data.

Planning inputs settled by this decision:

| Input | Recorded value | Status |
|---|---|---|
| Significance level α | 0.05, one-sided (Rule A) | owner-fixed now |
| Target power | 0.80 | owner-fixed now |
| Margin M | +0.10 (D-02, unchanged) | approved, frozen only in preregistration |
| Endpoint | S-02 category-balanced per-sequence AP50, paired Δ | fixed |
| Variance input | sd of paired per-sequence ΔAP50 from the development pilot | estimated at pilot |
| Expected effect | ΔAP50 from the development pilot | estimated at pilot |
| Exclusion / missing-data rate | observed in the pilot and recorded | estimated at pilot |
| Design effect | recorded from the category-stratified analysis; if not estimable, a conservative value is fixed before the calculation | recorded before calculation |
| Test procedure | paired sequence bootstrap, 1,000 resamples, percentile | fixed |
| Equation version | `g5-paired-normal-approx-v1` (or a successor recorded before use) | fixed |

α and power are planning inputs, not acceptance thresholds; they may be changed only by a recorded
amendment made before the calculation, never after seeing n or pilot results.

Model-freeze and no-selection safeguards: candidate weights, calibration mapping, inference code and
configuration are frozen with hashes before the pilot; the comparator is trained and frozen under the
same protocol before the pilot; the pilot is labelled exploratory and uses permitted development
sequences only; it never touches the sealed holdout; the pilot may estimate variance and effect size
but may not be used to choose among model variants, tune thresholds, select the estimand, or revise the
acceptance rule; if the model changes after the pilot, the pilot is invalid for planning (new pilot
and new freeze required); pilot sequences are never reused as confirmatory sequences; no sample-size
claim exists until the calculation is recorded and the preregistration is frozen.

The ADR-014 "discordance" input is a paired-binary McNemar quantity and is not valid for a continuous
AP50 endpoint; the Stage 1D McNemar table must not be reused. The Forge ≈1,300 estimate remains
REPORTED/UNVERIFIED and is not adopted.

---

## 7. Evaluator identity and freeze (F-13)

A frozen preregistration must record, in addition to the convention choices:

* `evaluator_manifest_sha256` — content hash of the evaluator manifest
  (`RHAN-ATLAS/14_VALIDATION/G5_EVALUATOR_MANIFEST.sha256` / `.json`);
* `test_suite_sha256` — content hash of the conformance test files;
* `dependency_lock_sha256` — content hash of the pinned dependency lock
  (`RHAN-ATLAS/13_AUDIT_AND_REPRODUCIBILITY/G5_EVALUATOR_DEPENDENCY_LOCK.json`);
* `frame_manifest_sha256` — content hash of the authoritative frame manifest;
* `resample_seed` — the integer seed for the PCG64 bootstrap;
* `prng_convention`, `draw_order`, `quantile_convention` — the S-09 numerical conventions (§4).

The evaluator manifest covers: evaluator source modules, canonical serialization, conformance/oracle
tests, `pyproject.toml` and the pinned dependency lock. It is deliberately `UNFROZEN` while the source
and dependency set is still changing: the evaluator hash may only enter a preregistration once the
source and dependency set stop changing and the conformance suite passes on the final bytes. Do not
freeze the final evaluator hash until the source and dependency set are stable.

---

## 8. Freeze requirements

A single preregistration record (analogous to `stage1d_preregistration_v1`) must be created and hashed
before any test access, containing: comparator definition and code hash; metric definition; matching
protocol (IoU 0.50); margin M (frozen value); uncertainty method and resample count (1,000); sample-size
calculation with all ADR-014 inputs; holdout population definition and construction rule; exclusion
list of exposed sequences; artifact hashes (checkpoint, ontology version, preprocessing version);
evaluator, test-suite, dependency and frame-manifest hashes (§7); the evaluator version and its hash;
AP convention (all-point, `tie_mode="group"`); exclusion rules (quarantine, GT-free sequences,
GT-free categories) and the one-shot deviation policy; the exact G5 report schema (primary,
per-category, per-sequence distribution, diagnostics, deviations). The record's SHA-256 is recorded in
the manifest and treated as immutable. No refitting, threshold adjustment or margin change after opening
test. The baseline-relative gate is reported as a paired comparison on the untouched holdout only.
Describing an exposed partition as a fresh holdout is prohibited (D-10).

The holdout is reserved and sealed before development outcomes can influence its selection; the pilot
cannot precede trained heads. Order: decisions → transcription → D-14 amendment → reserve/audit/seal
→ training → pilot → n → freeze → Stage 9.

---

## 9. What this normative record does not change

G5 remains NOT RUN; G4 remains FAIL; U-01 remains OPEN; Wave 4 remains BLOCKED; ADR-016 remains
PROPOSED and is not edited; the acceptance margin (M = +0.10) and all other thresholds are unchanged;
the 1,019-sequence exposure classification and quarantine registry are unchanged; no data was acquired,
no model trained, no holdout constructed or opened, no commit made. Nothing is frozen. Every decision
in this record is reversible until the preregistration is frozen.

---

## 10. Conformance evidence (evaluator, not G5 evidence)

Synthetic tests establish evaluator correctness only and are never reported as G5 evidence.

| Clause | Implementation | Verification |
|---|---|---|
| S-01 all-point AP | `detection.ap50` all-point envelope integration | `test_rhan_atlas_g5_v2_semantics_reference.py` |
| S-02 / S-03 | `aggregation.category_balanced_sequence_ap50_report`; `sequence_ap50` excludes GT-free sequences; `ap50` raises on GT-free populations | `test_rhan_atlas_g5_approved_contract.py`, `test_rhan_atlas_g5_aggregation_reconciliation.py` |
| S-02 / S-09 uncertainty | `bootstrap.category_balanced_paired_bootstrap`; `aggregation.category_balanced_sequence_ap50_paired_report`; `acceptance.ap50_rule_a_decision`; `G5EvaluationResult.from_category_balanced_paired_report` | `test_rhan_atlas_g5_category_balanced_bootstrap.py` |
| S-04 | `detection.match_detections` confidence-group maximum-cardinality / total-IoU / canonical-ID matching; `detection.ap50` group thresholds | `test_rhan_atlas_g5_tied_matching_oracle.py`, `test_rhan_atlas_g5_v2_independent_audit.py` |
| S-05 / S-06 | `g5_contract.check_evaluation_contract` (64 candidates/frame, failure aborts, GT-free integrity); `detection_calibration` raises instead of skipping | `test_rhan_atlas_g5_approved_contract.py` |
| S-07 / S-08 | Existing point-ECE / two-sided-Brier helpers unchanged and compatible | `test_rhan_atlas_g5_v2_semantics_reference.py` |
| S-09 | `G5EvaluationResult.ap50_acceptance_rule` serialized and validated | `test_rhan_atlas_g5_approved_contract.py` |
| S-11 | `g5_contract.FrameManifest` / `FrameRecord` / `check_evaluation_contract`; mandatory frame identity | `test_rhan_atlas_g5_approved_contract.py` |
| F-10 provenance | `inference.provenance` + `inference.emission` | `test_rhan_atlas_g5_query_provenance.py`, `test_rhan_atlas_g5_query_emission.py` |
| F-13 evaluator manifest | `evaluation.evaluator_manifest` | `test_rhan_atlas_g5_evaluator_manifest.py` |
| F-01 bootstrap | raises on a missing preregistered category; PCG64/draw order/linear interpolation recorded | `test_rhan_atlas_g5_category_balanced_bootstrap.py` |
| F-02…F-09, F-14 | remediation fixes | `test_rhan_atlas_g5_contract_remediation.py` |

---

## Provenance

- `G5_OWNER_DECISION_RECORD_2026-11-28.md` (owner decisions S-01…S-11; R-01…R-04).
- `G5_V2_EVALUATION_SEMANTICS_DECISIONS.md` (measurements and reference tests).
- `G5_AGGREGATION_ESTIMAND_RECONCILIATION.md` (estimand arithmetic).
- `G5_CRITICAL_PATH_RECONCILIATION.md` (gate order H-0…H-9).
- `G5_D14_SOURCE_INDEPENDENCE_ASSESSMENT.md` (holdout source).
- `rhan_atlas/evaluation/` implementation and `tests/test_rhan_atlas_g5_*`.
- Predecessor draft: `WAVE_03_G5_V2_EVALUATION.md` (`g5-eval-v2` DRAFT, retained as scope/proposal history).
