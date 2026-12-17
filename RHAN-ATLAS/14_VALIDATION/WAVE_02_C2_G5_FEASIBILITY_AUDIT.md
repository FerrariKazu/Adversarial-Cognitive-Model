# C2 Feasibility Audit — G5 Perception Evaluation

**Status:** AUDIT COMPLETE · **G5 still NOT RUN** · **Date:** 2026-11-26  
**Baseline contract:** `WAVE_03_G5_EVALUATION.md` (`g5-eval-v1`, `g5-threshold-proposal-v1`)

This audit identifies unfinished foundations. It is **not** a reason to reduce
RHAN's intended scope. All 16 ambitions remain in scope (see the 16-row register
below). No thresholds are frozen by this audit; no test data are accessed.

## 1. Ambition-retention register (16 ambitions)

| # | Ambition | Status | Evidence / blocker | Next action |
|---|---|---|---|---|
| 1 | Probabilistic temporal perception (FL-RBPF) | Implemented; C1-C partial | `ukf.py`, `particles.py`, `weights.py`, `resample.py`, `mh.py`, `filter.py` implemented; G3 pass, G4 measured fail; RNG-resume and MH corruption fixed; retained-lag target implemented but not enabled for 512-particle G4 | Close factor/death support in the lag target; revise G4 support thresholds |
| 2 | Independent exact verification (G3 UKF, G4 FL-RBPF) | Complete for T≤2 small cases | `kalman_reference.py`, `flrbpf_reference.py`; 1000 T=1 and 200 T=2 cases run | Extend reference beyond T=2 only if needed |
| 3 | Assignment enumeration with tail certificates | Complete (Wave 2) | `assignment.py`, `dispatch.py`, `result.py`, oracle | Maintain |
| 4 | Murty/branch-and-bound disjoint dispatch | Complete (Wave 2) | `dispatch.py`, tests pass | Maintain |
| 5 | Continuous 8-D UKF state | Complete (C1-A) | UKF vs Kalman agreement ~4e-12 mean/cov; G3 NEES and coverage pass | Maintain |
| 6 | Fixed-lag smoothing | Implemented; unverified against exact smoother | `smoothing.py` implemented; smoothed marginals produced | Add exact smoother reference |
| 7 | Boundary checkpointing | Partial | `checkpoint.py` particle round-trip passes; RNG stream state not stored | Add RNG-state checkpoint contract |
| 8 | Visual encoder identity (DINOv2 ViT-B/14) | Complete (Wave 3) | Checkpoint loaded, shape verified | Maintain |
| 9 | Detection/box/mask/color/visibility heads | Not started | No trained heads, no box/mask/color/visibility supervision | C2/C3 prerequisite work |
| 10 | Factor calibration (ECE ≤ 0.05) | Not started | No calibrated artifacts; code returns UNCALIBRATED | Fit on validation only |
| 11 | G5 held-out evaluation | NOT RUN | Test data excluded; thresholds unfrozen | Complete C2 prerequisites |
| 12 | Evidence integration (factors, conflicts) | Complete (Wave 1) | Evidence store, conflicts, reliability | Maintain |
| 13 | Audit/serialization/config immutability | Complete (Wave 1) | Schemas, manifest | Maintain |
| 14 | Runtime config & budgets | Complete (Wave 1) | `runtime.py`, validation | Maintain |
| 15 | Synthetic acceptance definitions (G6-S) | Proposed (C3) | `WAVE_02_C3_SYNTHETIC_G6_ADR.md` written; not frozen | Freeze thresholds after G4 revision |
| 16 | Real-data acceptance (G6-R) | Blocked on G5 | Requires G5 completion | After G5 |

## 2. Feasibility findings

### 2.1 Supervision gaps (unchanged from G5 contract)

- No box, mask, color, or visibility supervision exists in the current manifest
  (`STAGE1B_ACQUISITION_MANIFEST.json`, 767 records, 480/160/127 train/val/test).
- `camera_name` is null; no filename-derived provenance is permitted.
- Color family has no valid labels anywhere in CO3D development records.
- Visibility is synthetic-only.
- Objectness is not an existence target; missed detection is not `entity_present=0`
  without a detection-probability/visibility model.

### 2.2 Threshold status

All G5 numerical thresholds remain **PROPOSED — NOT FROZEN**:
AP50 ≥ 0.70 and ECE ≤ 0.05 are source targets; box IoU 0.50, mask IoU 0.40,
category top-1 0.60, visibility macro-F1 0.50 are proposals requiring approval.
Color top-1 is unresolved. Factor NLL has no numerical threshold. Worst-class ECE
and reliability curves are informational only.

This audit does **not** freeze any threshold. Freezing requires the approved
threshold document and trained artifacts.

### 2.3 Sample size and statistics

The Forge 1 pp estimate (≈1,300) is REPORTED/UNVERIFIED and is not an automatic
G5 sample-size requirement. A Wave 3 pilot and a frozen power calculation are
required. Sequence-level bootstrap (1,000 resamples) is the specified unit;
frames are not independent.

### 2.4 What is feasible now

- C1 (probabilistic filter) can be completed and verified independently of G5.
- G3 (UKF NEES) and G4 (FL-RBPF KL) can be run on synthetic data with
  independent references.
- C3 can define synthetic G6 acceptance (`G6-S`) separately from real-data G6
  (`G6-R`) without touching test data.

### 2.5 What is not feasible now

- No G5 evaluation can be claimed: no trained heads, no calibration artifacts,
  no frozen thresholds, no test access.
- No real-data G6 claim until G5 completes.
- No color-factor claim (no labels).
- No existence-probability claim (no model).

## 3. Required before G5 can run

1. Freeze dataset manifest completeness (resolve 767 vs 1,145 JPEG discrepancy).
2. Obtain or construct box/mask supervision for train/val (or declare heads
   out of scope with documented justification).
3. Train and calibrate heads on train/val only (specification in `G5_DATA_NEEDS_REPORT.md` §6 step 3 and `G5_MODEL_IMPROVEMENT_PLAN.md`; not duplicated here).
4. Freeze calibration artifacts with SHA-256.
5. Approve and freeze numerical thresholds.
6. Run pilot power calculation; freeze sample-size plan.
7. Only then open held-out test data once.

## 4. Conclusion

G5 remains NOT RUN. C1 and C3 proceed on synthetic data. The 16 ambitions are
retained; unfinished foundations are documented, not used to cut scope.
