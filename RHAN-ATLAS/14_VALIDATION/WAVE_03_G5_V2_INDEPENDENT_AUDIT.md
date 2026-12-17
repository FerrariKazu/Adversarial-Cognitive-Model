# Wave 3 G5-v2 — Independent Adversarial Audit

**Status:** AUDIT COMPLETE · **G5 NOT RUN** · **ADR-016 PROPOSED** · **G4 FAIL** · **U-01 OPEN** ·
**Wave 4 BLOCKED** · **Date:** 2026-11-27
**Companion contract:** `WAVE_03_G5_V2_EVALUATION.md` (`g5-eval-v2`)
**Audited implementation:** `rhan_atlas/evaluation/` + `rhan_atlas/perception/detection_evaluation.py`
**Independent tests:** `tests/test_rhan_atlas_g5_v2_independent_audit.py` (33 tests, all pass)

This audit examines the evaluation machinery only. It does not authorize training,
data acquisition, holdout opening, or any G5 claim. G5 remains NOT RUN.

---

## 0. Repository state verified

- Git HEAD: `92dc07c` (Add Stage 0B authorization-gate correction and tests). Working tree
  contains pre-existing untracked/modified paths (audit artifacts, RHAN-ATLAS tree). No commit made
  by this audit.
- Manifest: `RHAN-ATLAS/MANIFEST.sha256` reports 241 entries; `sha256sum -c` reports 3 mismatches
  (`14_VALIDATION/ACCEPTANCE_MATRIX.md`, `CONSISTENCY_REPORT.md`, `IMPLEMENTATION_STATUS.md`)
  from pre-existing edits not reflected in the manifest. The manifest must be regenerated after any
  documentation change; see §9.
- G5-v2 contract: `g5-eval-v2` (DRAFT), successor to `g5-eval-v1`.
- ADR-016: PROPOSED (partially approved: D-02, D-03, D-04, D-05, D-06, D-07, D-08, D-09,
  D-12, D-13, D-15; D-01, D-10, D-11, D-14 pending).
- External blockers: B-01…B-10 (all open).
- U-01: OPEN.
- Evaluation package: 6 modules; shim present; 13 original synthetic tests + 33 independent audit
  tests = 46 G5-v2 tests, all pass; 213 broader RHAN tests pass.

---

## 1. AP50 evaluator audit

### 1.1 Convention identified (must be recorded before freeze)

The implementation uses the **VOC 2010+ all-point interpolation** of average precision:
predictions are sorted by score descending; precision is monotonically non-increasing after
right-to-left maximisation; AP = sum over recall steps of (Δrecall × precision). This is a
legitimate, common convention, but it is **not named in the contract**. The contract must
explicitly state the AP integration convention (all-point vs. 11-point vs. COCO area) before
preregistration freeze, because AP values differ across conventions. **Flagged: contract gap.**

### 1.2 Matching

- One-to-one greedy by IoU descending: **implemented correctly** (`match_detections`).
- Same-category restriction: **implemented** (`class_aware=True` default; `category` equality).
- IoU threshold inclusive at 0.50 (`iou >= 0.50`): **matches contract** ("IoU ≥ 0.50").
- Duplicate proposals treated as false positives: **correct** (second match to same GT skipped,
  `pred_is_tp` stays False).
- Tie-breaking: IoU desc → score desc → prediction index → ground-truth index. Deterministic.
  **Adequate but undocumented**; contract should freeze tie-breaking.

### 1.3 Independent verification (hand-calculated)

All of the following were independently constructed and pass:

| Case | Expected | Result |
|---|---|---|
| Perfect single detection | AP50 = 1.0 | pass |
| FP with higher score than TP (1 GT) | AP50 = 0.5 | pass |
| Duplicate + separate GT (2 GT) | TP=2, FP=1 | pass |
| Two GTs, both detected | AP50 = 1.0 | pass |
| Identical confidence, index tie-break | AP50 = 1.0 | pass |
| IoU exactly 0.50 | match included | pass |
| IoU just below 0.50 | no match | pass |
| Touching boxes (IoU 0) | no match | pass |
| Overlapping GTs, prediction picks higher IoU | match to higher-IoU GT | pass |
| Two categories, both perfect | macro AP = 1.0 | pass |

### 1.4 Defects found and corrected

1. **`MatchResult.fn` always returned 0.** Corrected to `num_ground_truths − matched_gt_count`
   (added `num_ground_truths` field populated in `match_detections`). This is required for recall
   reporting and for the non-conflation audit trail.
2. **Dead heuristic `_box_to_xyxy`** (ambiguous center-size vs. xyxy) removed; box coercion is
   now unambiguously xyxy, matching the contract's normalized-coordinate requirement. Center-size
   inputs must use `Box.from_center_size` explicitly.

### 1.5 Ambiguities / flagged (not silently resolved)

- **Empty ground truth convention.** `ap50` returns 1.0 if no predictions and 0.0 if predictions
  present when there is no ground truth. The contract does not define AP for GT-empty sequences.
  The constructed single-object domain should have a GT per frame, so this should not arise in
  confirmatory evaluation, but the convention must be frozen (or GT-empty sequences excluded) in
  preregistration. **Owner decision required.**
- **Empty sequence (no preds, no GT)** returns 1.0. Same flag.
- **Macro vs. micro averaging over categories.** Implementation macro-averages over categories
  present in ground truth. The contract does not state the aggregation. On a class-imbalanced
  population this changes AP50. **Owner decision required** (macro is the VOC/COCO convention
  and is retained, but must be frozen in preregistration).
- **Frame grouping.** Matching groups by `(sequence_id, frame_id)` when `frame_id` is present;
  if `frame_id` is None, all predictions/GTs in a sequence are pooled into one matching group,
  permitting cross-frame matches. The contract assumes per-image detection. Real pipelines must
  populate `frame_id`. **Flagged: implementation assumes caller supplies frame_id.**
- **Tie-breaking in PR curve** uses prediction index as secondary key after score. Standard but
  not contract-frozen. **Flagged.**
- **No-GT sequences in `sequence_ap50`** are retained with the above convention. **Flagged.**

### 1.6 Coordinate system and box validity

- `Box` enforces normalized `[0,1]` xyxy with non-negative width/height. **Correct and matches
  contract.**
- `Box.from_center_size` provided for explicit conversion. **Correct.**
- Zero-area (point) boxes are accepted; their IoU is 0. Acceptable but worth noting if
  degenerate predictions occur.

---

## 2. Prior-only baseline audit

### 2.1 What is implemented

The evaluation package does not implement the prior-only detector itself (it is a model/comparator
outside this package). It provides:

- `estimate_prior(predictions, ground_truths)` → marginal detection rate (TP / emitted candidates)
  on a supplied population.
- Matching/AP/calibration primitives that the prior-only detector's fixed outputs are fed into.

### 2.2 Determinism and image-independence

- The prior-only detector, per contract §3.1, predicts a fixed box at the marginal
  location/scale and a constant objectness prior, with no learned image features.
- `estimate_prior` is a pure function of its inputs; given the same validation population it
  produces a bit-identical prior. **Deterministic.**
- The prior is estimated from a **supplied** population. The function cannot enforce that the
  population is validation (not test). **Leakage prevention is a caller/preregistration
  responsibility**, not an implementation guard. The contract must require the prior-estimation
  population hash to be recorded in the preregistration artifact. **Flagged.**

### 2.3 Predicted box / proposal generation (not implemented here)

The prior-only detector's box generation (marginal location/scale) and confidence (constant
prior) are **not in this package**. They must be specified in the preregistration artifact:
checkpoint/algorithm hash, exact outputs, preprocessing version, matching, NMS/score handling,
AP library and version. **External dependency: comparator implementation + preregistration.**

### 2.4 Scientific scope (important caveat)

Superiority over an image-independent prior is **not** equivalent to superiority over established
visual detectors (e.g., COCO-pretrained detectors). The approved comparator is deliberately weak
and deterministic (D-02a). A pass establishes only that the candidate beats a marginal,
image-independent reference on the constructed single-object domain. It does **not** establish
real-world detection competitiveness. The absolute AP50 ≥ 0.70 target is retained as an
aspirational reference for any future real-detection evaluation. This scope limitation must be
stated verbatim in any G5 report.

### 2.5 Optional untrained detector

Retained as a non-gating negative control per contract. Not implemented here; same
preregistration requirements apply. Does not gate the pass.

---

## 3. Detection calibration audit

### 3.1 Candidate population and filtering

- `detection_calibration_labels` operates on **all emitted candidates** passed in; no confidence
  floor is applied inside the function. **Matches contract** (predictions not pre-filtered).
- However, the function cannot know whether upstream code filtered candidates before constructing
  `DetectionCandidate` lists. If upstream emits only high-confidence queries, calibration is
  computed on a selected subset, producing optimistic ECE. **Selection-bias risk: flagged.** The
  contract must freeze candidate-population semantics (all 64 queries vs. filtered proposals) and
  the preregistration must record the emission rule. **Owner decision required (candidate-population
  semantics).**

### 3.2 Ground-truth matching and one-to-one assignment

- Uses `match_detections` (IoU-descending, one-to-one, same category, threshold 0.50). **Correct.**

### 3.3 Positive / negative construction

- TP → target 1; FP, duplicate, unmatched proposal → target 0. **Correct.**
- Missed GT excluded (no fabricated row). **Correct and verified by independent tests.**
- Missed GT count now reported as `n_missed_gt` for transparency (added in this audit). Note:
  calibration performance on emitted candidates **does not establish detection coverage**; a
  candidate set with high ECE but low recall can still pass calibration. Coverage/recall is a
  separate AP50/recall statistic. This must be stated explicitly in any G5 report.

### 3.4 ECE binning

- 15 equal-width bins over [0,1], last bin inclusive. **Matches contract §4.7.**
- Empty bins skipped (contribute 0). **Standard.**
- Per-bin breakdown now available via `binary_ece_bins` (added in this audit) to satisfy the
  "report all 15 bins" requirement. **Correct.**

### 3.5 Brier and NLL

- Binary Brier = mean((score − target)²). **Correct.**
- NLL = −mean(t log s + (1−t) log(1−s)) with clipping at 1e-12. **Correct.**

### 3.6 Prior-only Brier baseline

- Constant prior applied to the **same targets** (same candidate population). **Correct.**
- Prior value supplied by caller; function does not estimate it (leakage prevention is caller's).
  **Correct separation.**
- **Partial gap corrected in this audit:** prior Brier/NLL were previously only computed globally
  (pooled). They are now also computed per-sequence and aggregated by unweighted mean, consistent
  with the model's sequence-level aggregation (§4.10). `aggregated_prior_brier` /
  `aggregated_prior_nll` added to `DetectionCalibrationResult`.
- Bootstrap CI for Brier improvement requires per-sequence model-vs-prior differences; these are
  now available in `per_sequence`.

### 3.7 Sequence-level aggregation

- Per-sequence metrics computed from pooled predictions of that sequence; aggregated by unweighted
  mean (each sequence counts once). **Matches contract §4.10.**
- Sequences with no emitted predictions are skipped (no division by zero). **Reasonable, but the
  contract does not state whether empty-prediction sequences should contribute 0 or be skipped.**
  **Flagged: owner decision required.**

### 3.8 Calibration fitting separation

- `fit_objectness_calibration` enforces `fit_split == "validation"` (raises otherwise). **Correct.**
- Fit uses validation logits/targets only. **Correct.**
- Calibration artifact frozen (bytes + SHA-256) before test access is a preregistration
  responsibility, not enforced in code. **Flagged as process control.**

### 3.9 Non-conflation rule preserved

- Objectness is detection confidence, not existence. Missed GT is not converted to
  `entity_present = 0` and receives no fabricated score. **Verified by independent tests.**
- Calibration claims do not extend to category/color/visibility/existence. **Preserved.**

### 3.10 Defects found and corrected

1. Per-sequence prior metrics missing → added.
2. No missed-GT count in result → added `n_missed_gt`.
3. No per-bin ECE breakdown → added `binary_ece_bins`.
4. No immutability enforcement on frozen preregistration → added `__setattr__` guard.

---

## 4. Statistical evaluation audit

### 4.1 Paired sequence bootstrap

- Sampling unit is the sequence (resampling indices of the per-sequence arrays). **Correct.**
- Same resampled indices applied to both candidate and comparator arrays. **Correct.**
- Estimator: mean difference across resampled sequences. **Consistent.**
- Percentile CI at configured alpha. **Matches contract (95% percentile bootstrap).**
- Seed via `np.random.default_rng(seed)`. **Reproducible.**
- **Validation added in this audit:** `n_resamples >= 1`, `alpha in (0,1)`, finite values.
- **Degenerate cases:** n=1 resamples the single sequence every draw (CI collapses to point).
  Handled without crash but produces a degenerate interval. Should be reported as underpowered.
  **Flagged.**
- **Empty/degenerate resamples** (e.g., all-NaN) now raise. Good.

### 4.2 Adequacy of 1,000 replicates

1,000 replicates is adequate for a point/interval estimate to roughly 1–2% Monte Carlo precision
on the 95% quantiles. For final confirmatory reporting, 10,000 replicates would reduce quantile
Monte Carlo noise, but the contract freezes 1,000. **Do not change without preregistration
amendment.** Reported as a limitation: tail-quantile Monte Carlo variability of a few percent.

### 4.3 Category imbalance and sequence weighting

- Unweighted mean over sequences (each sequence counts once). **Matches contract §3.6/§4.10.**
- Sequences with differing frame counts are not frame-weighted. This is the contract's stated
  unit; changing it would require an ADR. **Noted.**

### 4.4 Preregistration record integrity

- Required fields validated: comparator name, resample count, confidence level, IoU threshold,
  and (when frozen) margin, sample-size inputs, holdout population, comparator code hash,
  artifact hashes. **Mostly correct.**
- **Strengthened in this audit:** frozen records now require `artifact_hashes` (previously
  optional, below contract §3.9).
- **Immutability:** now enforced via `__setattr__` guard after freeze. **Corrected.**
- Hash validation: `canonical_sha256` + `matches_hash`. **Correct.**
- Created-at timestamp recorded. **Correct.**
- **Remaining gaps flagged:**
  - `sample_size` (the computed n) is not required when frozen, although a frozen power
    calculation should supply it. The contract leaves sample size unresolved, so this is
    consistent with current state but should be required once a power calculation exists.
  - `exclusion_list` (exposed sequences) is not required when frozen; contract §3.9 requires it.
    **Owner decision / strengthening opportunity.**
  - No explicit `verify(stored_hash)` method beyond `matches_hash`; adequate.
  - `created_at` is wall-clock (non-deterministic) and is included in canonical bytes, so
    record hashes are not reproducible across re-creation. Acceptable for a single frozen record
    but should be noted.

---

## 5. Owner decisions still required

The following are **not** decided by this audit; they are presented with trade-offs.

1. **AP50 acceptance interpretation.**
   - (a) Lower 95% CI bound of ΔAP50 > M = +0.10 (stricter; adopted in v2).
   - (b) Point estimate ≥ +0.10 with separate superiority test (lower CI > 0).
   - Trade-off: (a) is conservative and prevents passing on noise; (b) may pass with a point
     estimate that is statistically consistent with zero. Current v2 adopts (a); owner may
     override before freeze.

2. **Confirmatory sample size and power calculation.**
   - No frozen sample size exists. Forge ≈1,300 is REPORTED/UNVERIFIED. Requires ADR-014
     inputs (significance level, power, true difference, sequence-level variance, paired design,
     test procedure, allocation, clustering adjustment, exclusion rule, equation, version).
   - Trade-off: blocking until inputs are gathered delays G5; proceeding without them makes any
     power claim unverifiable. Must remain unresolved until gathered.

3. **ECE acceptance: point estimate vs. uncertainty-bound.**
   - Contract currently requires ECE ≤ 0.05 as a point estimate. Should it require an upper
     confidence bound ≤ 0.05? Trade-off: point estimate is simpler and matches source target
     wording; an upper bound is more defensible but needs bootstrap specification. **Flagged.**

4. **Brier improvement: point vs. CI.**
   - Contract requires 95% sequence-level bootstrap interval for the difference excluding zero.
   - Trade-off: already specified; confirm whether one-sided or two-sided CI. Currently two-sided
     (alpha/2 each tail). **Flagged for confirmation.**

5. **Candidate-population semantics.**
   - All 64 object queries vs. filtered proposals. Affects ECE, Brier, and selection bias.
   - Trade-off: all queries is more faithful to "stated confidence" but requires the model to
     emit all queries; filtering inflates apparent calibration.

6. **AP aggregation (macro vs. micro) over categories.** Flagged (§1.5).

7. **Empty-GT / empty-sequence AP convention.** Flagged (§1.5).

8. **Empty-prediction-sequence handling in calibration aggregation.** Flagged (§3.7).

9. **AP integration convention** (all-point vs. 11-point vs. COCO). Flagged (§1.1).

10. **Tie-breaking rules** in matching and PR construction. Flagged (§1.2, §1.5).

---

## 6. Independent test cases and results

- New file: `tests/test_rhan_atlas_g5_v2_independent_audit.py` — 33 tests, all pass.
- Existing file: `tests/test_rhan_atlas_g5_v2_evaluation.py` — 13 tests, all pass (1 updated to
  supply `artifact_hashes` under strengthened validation).
- Wave 3 perception regression: `tests/test_rhan_atlas_wave3_perception.py` — pass (included in
  64-test run).
- Combined run: 64 passed in 2.38s (G5-v2 + independent + wave3 perception).
- Broader RHAN suite: 213 rhan_atlas-tagged tests pass.

Independent tests include: exact IoU boundary, IoU=0.50 inclusion/exclusion, duplicate and
multi-GT matching, overlapping-GT selection, identical-confidence tie-break, hand-calculated AP
(FP-higher-score = 0.5), two-GT perfect, empty pred/GT conventions, class-specific macro
average, box validity, calibration labels, Brier/NLL hand calculations, ECE bin count/sum,
missed-GT exclusion and count, bootstrap determinism and paired-index sanity, preregistration
immutability and hash verification, result serialization passed logic, MatchResult.fn, per-sequence
prior aggregation, empty-population NaN, prior Brier constant, coverage non-implication,
sequence_ap50 keys, center-size constructor, estimate_prior, validation requirements,
fit validation-only.

---

## 7. Implementation defects and corrections made

| # | Defect | File | Correction |
|---|---|---|---|
| 1 | `MatchResult.fn` always 0 | `detection.py` | Added `num_ground_truths` field; `fn` now computed. |
| 2 | Dead ambiguous `_box_to_xyxy` heuristic | `detection.py` | Removed; coercion is unambiguously xyxy. |
| 3 | Prior Brier/NLL only global, not per-sequence | `detection_calibration.py` | Added per-sequence prior metrics + `aggregated_prior_brier`/`aggregated_prior_nll`. |
| 4 | No missed-GT count in calibration result | `detection_calibration.py` | Added `n_missed_gt`. |
| 5 | No per-bin ECE breakdown (contract: report all 15 bins) | `detection_calibration.py` | Added `binary_ece_bins`. |
| 6 | Frozen preregistration mutable | `preregistration.py` | Added `__setattr__` immutability guard. |
| 7 | Frozen preregistration did not require `artifact_hashes` | `preregistration.py` | Added requirement. |
| 8 | Bootstrap lacked input validation | `bootstrap.py` | Added n_resamples/alpha/finite checks. |
| 9 | `binary_ece_bins` not exported | `__init__.py` | Exported. |

No frozen threshold, margin, or requirement was weakened. No test was weakened to make checks pass
(the one test update supplies a newly required field).

---

## 8. External blockers (unchanged)

B-01…B-10 remain open: banana admission, data-use authorization, head-training authorization,
annotation acquisition, confirmatory holdout source, sample-size/power calculation, supervisor/
institutional approvals, Amendments 1.2/1.3 (U-01), storage budget, untouched holdout. G5 remains
NOT RUN; Wave 4 blocked; all 16 architectural ambitions retained.

---

## 9. Manifest integrity

The manifest currently has 3 pre-existing mismatches. After this audit's documentation addition
(this file), the manifest must be regenerated from `RHAN-ATLAS/`:

```
cd RHAN-ATLAS && find . -type f ! -name MANIFEST.sha256 \
  ! -path './rhan-system-architecture-specification/*' -print0 | \
  LC_ALL=C sort -z | xargs -0 sha256sum > MANIFEST.sha256
```

Then verify with `sha256sum -c MANIFEST.sha256`. No commit made.

---

## 10. Updated G5 readiness assessment

- **G5-v2 contract:** DRAFT (scope frozen; numerical pass criteria partially frozen).
- **Evaluation machinery:** strengthened and independently audited; 46 synthetic tests pass.
  Machinery is trustworthy for future use, subject to the flagged ambiguities being resolved.
- **G5 status:** NOT RUN. No model trained, no calibration artifact fitted on real data, no frozen
  threshold, no untouched holdout, no metric claim.
- **ADR-016:** PROPOSED (partially approved).
- **G4:** FAIL (independent blocker).
- **U-01:** OPEN.
- **Wave 4:** BLOCKED.
- **All 16 architectural ambitions:** retained.

The evaluation machinery is now trustworthy enough to be used once the owner decisions in §5 and
the external blockers in §8 are resolved and a preregistration artifact is frozen before any test
access. No G5 claim is made by this audit.
