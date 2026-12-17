# Wave 3 G5-v2 — Implementation and Verification Report

**Status:** REPORT ONLY — **G5 NOT RUN** · **Date:** 2026-11-27

## 1. G5-v2 draft

- `RHAN-ATLAS/14_VALIDATION/WAVE_03_G5_V2_EVALUATION.md` (`g5-eval-v2`).

## 2. Requirements inherited from v1

- All v1 frozen requirements (implementation identity, preprocessing, ontology,
  sequence unit, calibration-fit rule, metrics, baseline list, uncertainty method,
  test-exclusion rule) preserved unchanged. No frozen threshold relaxed or removed.

## 3. Approved ADR-016 decisions reflected

- D-02, D-03, D-04, D-05, D-06, D-07, D-08, D-09, D-12, D-13, D-15 reflected
  in `g5-eval-v2` scope and semantics. D-01, D-10, D-11, D-14 remain pending.

## 4. Unresolved owner decisions

- D-01, D-10, D-11, D-14 (supervisor/institutional).
- Margin M approved but not yet frozen in preregistration artifact.
- Confirmatory sample size unresolved pending ADR-014 inputs.
- Statistical pass condition recorded as interpretation (a): lower 95% CI bound of
  ΔAP50 > M. Owner may override before freeze.

## 5. Implementation prerequisites completed

- `rhan_atlas/evaluation/` package: detection matching/AP50, detection-factor
  calibration, sequence-level aggregation, paired bootstrap, preregistration
  record, result serialization. Compatibility shim in
  `rhan_atlas/perception/detection_evaluation.py`.
- Continuous (Gaussian) calibration code: **not implemented** (not needed for
  G5-v2 pass criteria; D-12 deferred).

## 6. Synthetic evaluator tests

- `tests/test_rhan_atlas_g5_v2_evaluation.py`: 13 tests, all pass.
- Command: `PYTHONPATH=".:/tmp/rhan_verify_venv/lib/python3.10/site-packages" python3 -m pytest tests/test_rhan_atlas_g5_v2_evaluation.py -q` → 13 passed.
- Existing perception tests unchanged: `tests/test_rhan_atlas_wave3_perception.py` → 18 passed.

## 7. External authorization blockers

- `RHAN-ATLAS/14_VALIDATION/WAVE_03_G5_EXTERNAL_BLOCKERS.md` (B-01…B-10).

## 8. Dataset and holdout status

- Stage 1B manifest 767 records, sequence-disjoint, 0 overlap. Test partition
  exposed: exploratory only. No untouched holdout constructed. No confirmatory
  claim possible.

## 9. Status

- G5: NOT RUN. ADR-016: PROPOSED. U-01: OPEN. Wave 4: blocked. No commit.

## 10. Independent adversarial audit (2026-11-27)

- Audit document: `RHAN-ATLAS/14_VALIDATION/WAVE_03_G5_V2_INDEPENDENT_AUDIT.md`.
- Independent tests: `tests/test_rhan_atlas_g5_v2_independent_audit.py` (33 tests, all pass).
- Corrections applied to `rhan_atlas/evaluation/` (MatchResult.fn, per-sequence prior metrics,
  n_missed_gt, binary_ece_bins, preregistration immutability + artifact_hashes requirement,
  bootstrap validation). No frozen threshold changed; no G5 claim made.