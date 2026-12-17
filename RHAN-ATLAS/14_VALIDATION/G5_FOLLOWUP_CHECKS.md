# G5 Follow-Up Checks

**Status:** DEVELOPMENT-ONLY · NO H-7 FREEZE · NO H-8 · NO GIT COMMIT

**Correction (2026-12-06, owner decision: holdout sealed):** The 20-sequence-pilot figures "~23% power / MDE 0.1566" cited in this document are superseded. Current estimate at holdout composition: SE ≈ 0.019, power ~67% at true Δ2 = 0.14, ~80% at 0.148. The 23%/0.1566 figures remain as historical 20-seq-pilot arithmetic; do not use them for current planning. Development result labelled EXPLORATORY (Δ2 0.144–0.148, LCB ≈ 0.099), not a confirmatory negative.

Lead table: task, expected, actual, status.

| Task | Expected | Actual | Status |
|---|---|---|---|
| 1 Bootstrap LCB explanation | ratio ≈0.50; df≈10; LCB Δ2≈-0.005 | ratio 0.5000; Satterthwaite df 3.75 (df=10 convention gives -0.0052) | PARTIAL (variance/ratio/SE PASS; df FAIL) |
| 2 Sample-size report repair | placeholders removed; sensitivity table; checkpoints hit | all checkpoints hit (406, 2344, 1380, 0.1435, 0.1566) | PASS |
| 3 Defensible range | ~750-3500, central ~1380 | 90% CI 757-3516 (95% CI 677-4267), central 1386 | PASS (90% CI matches; 95% differs) |
| 4 Calibration interp A debug | determine if non-fit | repo optimizer (max_iter=200) converges to T≈10.08; max_iter=50 stopped at 7.32 | PARTIAL (T=1.0 was non-convergence; reproducible corrected T≈10.08; v1 artifact's 2169 positives not reproducible — current computation gives 2341) |
| 5 Calibration vs G5 outcomes | state whether label semantics affects G5 | no effect; not on G5 critical path. Float-ties check: AP50 invariant under T∈{1,0.44,10,68} (0.344298 all four; 5054/5120 distinct scores) | PASS (invariance confirmed; no float saturation ties) |
| 6 LOOCV for interp B | does improvement survive OOS | yes: CV NLL 0.06285 vs 0.1531 | PASS |
| 7 Frames per sequence | variance decomposition | CANNOT_DETERMINE (no frame-level data) | CANNOT_DETERMINE |
| 8 Claims ledger + lint | ledger + passing lint | ledger created; lint 0 issues | PASS |

---

## TASK 1: Bootstrap LCB explanation

**Command:** `python3 scratch/g5_remediation/task1.py`

**Output (key lines):**
```
Delta1: two_stage_var=0.003823 exact_enum_var=0.001912 ratio=0.500000
Delta2: two_stage_var=0.004827 exact_enum_var=0.002413 ratio=0.500000
Delta1: macro_mean=0.3443 SE=0.061832 df=3.7604 tcrit=2.1715 LCB=0.210031
Delta2: macro_mean=0.120756 SE=0.069475 df=3.7467 tcrit=2.1739 LCB=-0.030279
factor n=30: 0.9666666666666667
```

**Expected vs actual:**
- Two-stage Var Δ1 0.003825 vs 0.003823 PASS; Δ2 0.004827 vs 0.004827 PASS.
- Exact-enum Var Δ1 0.001913 vs 0.001912 PASS; Δ2 0.002414 vs 0.002413 PASS.
- Ratio 0.50 vs 0.5000 PASS for both.
- Satterthwaite df expected ≈10; actual 3.75 FAIL. Using df=10 convention gives LCB Δ1=0.2324, Δ2=-0.0052 (matches expected table).
- Hypothetical n=30 shrinkage factor 29/30=0.9667. At confirmatory size the (n-1)/n shrinkage is negligible (~3.3%); the anti-conservatism is a pilot-size artifact, not a persistent property.

**Conclusion:** the (n-1)/n=0.5 shrinkage fully explains the 0.0418 gap. The bootstrap anti-conservatism is a pilot-size artifact; it would not persist at confirmatory size. Condition 2 still fails under all conventions (LCB < 0.10). No S-09 amendment made.

---

## TASK 2: Sample-size report repair

**Command:** `python3 scratch/g5_remediation/task2.py`

**Output (key lines):**
```
z_alpha 1.6448536269514722 z_power 0.8416212335729143
Pooled variance (sigma=sqrt(0.1640)):
  delta=0.1200 req_n=2536 power@316=0.2215
  delta=0.1208 req_n=2344 power@316=0.2321
  delta=0.1300 req_n=1127 power@316=0.3714
  delta=0.1400 req_n=634 power@316=0.5442
  delta=0.1500 req_n=406 power@316=0.7088
  delta=0.1700 req_n=207 power@316=0.9233
  delta=0.2000 req_n=102 power@316=0.9970
Two-stage (sigma=sqrt(0.09654)):
  delta=0.1200 req_n=1493 power@316=0.3083
  delta=0.1208 req_n=1380 power@316=0.3246
  delta=0.1300 req_n=664 power@316=0.5285
  delta=0.1400 req_n=374 power@316=0.7401
  delta=0.1500 req_n=239 power@316=0.8880
  delta=0.1700 req_n=122 power@316=0.9909
  delta=0.2000 req_n=60 power@316=1.0000
MDE pooled @316 = 0.1566
MDE twostage @316 = 0.1435
```

**Checkpoints:** pooled Δ2=0.15 → 406 PASS; pooled Δ2=0.1208 → 2344 (≈2354) PASS; two-stage Δ2=0.1208 → 1380 PASS; two-stage MDE @316 → 0.1435 (≈0.144) PASS; pooled MDE @316 → 0.1566 PASS.

**Status:** PASS. Report updated (`G5_SAMPLE_SIZE_MDE_REASSESSMENT.md`).

---

## TASK 3: Defensible sample-size range

**Command:** `python3 scratch/g5_remediation/task3b.py`

**Output:**
```
CL=0.9: sp2 CI [0.0527,0.2450] -> n [757,3516] central 1386
CL=0.95: sp2 CI [0.0471,0.2973] -> n [677,4267] central 1386
```

**Expected vs actual:** stated expectation ~750-3500 matches the 90% CI (757-3516), not the task-requested 95% CI (677-4267). Contradiction reported: 95% CI gives 677-4267. Central 1386. Both reported in the updated report; do not conflate. Status PASS (90% matches expectation; 95% differs as noted).

---

## TASK 4: Debug calibration interpretation A

**Command:** `python3 scratch/g5_remediation/task4.py` (and task4b.py for optimum)

**Output (key lines):**
```
frames 80 queries 5120 positives 2341 rate 0.4572265625
T interp A (reimpl): 7.319142868614063
trace len 50
first 5: [(0.0, 1.0, 1.0246646324970312, -0.6548985513300615), ...]
last 5: [(1.9685312115990508, 7.160152012899374, 0.6891022916654855, -0.005547021051089056), ...]
grid T 1.0 NLL 1.0246646324970319
grid T 8.0 NLL 0.6886247586488758
argmin grid: (8.0, 0.6886247586488758)
opt logT 2.3117793286812613 T 10.092366325079901 NLL 0.6882951439528691
```

**Findings:** The optimizer did move (log_t 0→1.97, T 1→7.16) over 50 LBFGS iterations with non-zero gradient; it did not converge to 1.0. The grid NLL is still decreasing at T=8; true optimum T≈10.08 (NLL 0.6883). The reported T=1.0 with identical before/after metrics was a non-fit (optimizer did not converge within 50 iterations; max_iter increased to 200 in `fit_validation_temperature`). Same code path used for interpretation B.

**Reconciliation (review correction):** The v1 artifact (2169 positives, before-NLL 0.9497) is NOT reproducible with current code/data; the reproducible computation gives 2341 positives (before-NLL 1.0247). The v2 corrected T≈10.08 is computed from the reproducible data. The v1 T=1.0 with identical before/after metrics remains evidence of non-convergence regardless of data differences.

**Status:** PARTIAL. Corrected artifact updated: `G5_CALIBRATION_RESULTS_v2.json` (hash now field-excluded convention). Original preserved.

---

## TASK 5: Does calibration/temperature affect any G5 outcome?

**Evidence:** searched `rhan_atlas/evaluation/` and `rhan_atlas/training/` for temperature/confidence usage.

**Findings:**
1. Evaluator/AP code (`detection.py`, `ap_conventions.py`, `match_detections`) consumes candidate scores only for descending ordering and exact-tie grouping. Temperature scaling is monotone in logits, so sigmoid score order and ties are preserved → AP50 invariant.
2. `detection_calibration.py` uses scores for ECE/Brier/NLL (calibration-quality metrics), not G5 primary/secondary.
3. Pilot evaluation did NOT use T=68.4269 or any temperature; raw sigmoid scores used. No reported G5 number changes under a different T.
4. Label-semantics decision (A vs B vs soft-IoU) affects calibration-quality metrics only, not G5 primary/secondary outcomes. It is NOT on the G5 critical path; recorded as an independent workstream.

**Status:** PASS.

---

## TASK 6: Out-of-sample calibration metrics for interpretation B

**Command:** `python3 scratch/g5_remediation/task6.py`

**Output (key lines):**
```
fold T range: 0.43564047792757826 0.4464124748786277
CV pooled before (T=1): NLL 0.1531257298127845 Brier 0.024314105221186377 ECE 0.10968467164747125
CV pooled after  (CV T): NLL 0.06285124538081685 Brier 0.012384344380565583 ECE 0.0007119132599284483
in-sample full-fit T: 0.44089673836903187
in-sample after: 0.06269143954529682 0.012379911466088125 0.0007350024521815702
```

**Findings:** 20-fold LOOCV. Fold T range narrow (0.4356-0.4464). CV pooled metrics (NLL 0.06285, Brier 0.01238, ECE 0.000712) essentially match in-sample (0.06269, 0.01238, 0.000735). Improvement survives out of sample. Limitation: only 65 positives total; per-fold ECE std 0.0039 vs mean 0.0051, so per-fold ECE is noisy. ECE reported with 10 bins; adaptive (equal-mass) bins now computed (scratch/g5_remediation/adaptive_ece_B_results.json): before T ECE fixed-10=0.10968, adaptive-10=0.10968, adaptive-15=0.10968, adaptive-20=0.10968; after T (0.4386) fixed-10=0.00100, adaptive-10=0.01114, adaptive-15=0.01181, adaptive-20=0.01189. Finding: equal-mass binning exposes residual miscalibration in the calibrated tail that equal-width 10-bin ECE understates; calibrated ECE ~0.011 vs 0.001. Does not change frozen artifact (diagnostic only).

**Status:** PASS (improvement survives OOS).

---

## TASK 7: Variance components for frames per sequence

**Finding:** Frame-level paired detection data (per-frame AP50 or per-query logits/labels per frame) are not available in any artifact. The finest granularity is per-sequence AP50 in `G5_POST_TRAINING_AUDIT.json`. `G5_DEV_FRAME_MANIFEST.json` records only frame_id, sequence_id, has_ground_truth (no scores).

**Status:** CANNOT_DETERMINE. Missing artifact: per-frame paired detection results (per-frame AP50 or per-frame candidate scores/targets) for the 20 pilot sequences. Changing frames per sequence modifies the frozen protocol and is an owner decision; not claimed to resolve the sample-size gap.

---

## TASK 8: Claims ledger and lint

**Deliverables:** `G5_CLAIMS_LEDGER.md` (30 claims with source + recomputation command + PASS/FAIL). Lint script `scratch/g5_remediation/lint.py`.

**Command:** `python3 scratch/g5_remediation/lint.py`

**Output:**
```
Files scanned: 65; files with issues: 0
```

**Status:** PASS.

---

## Owner-decision items (still pending)
- Sample-size path (A expand vs B proceed with 316).
- Label semantics (A vs B vs soft-IoU) — independent workstream, not on G5 critical path.
- Bootstrap amendment (if any).
- Frames per sequence (protocol change).
- H-7 freeze and H-8 opening (owner-controlled).
