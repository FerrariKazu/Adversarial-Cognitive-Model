# G5 Non-Mutating Dry Run Report

**Date:** 2026-12-05
**Scope:** Full confirmatory calibration path exercised on development data only. No holdout
touched. No training. No model change.

## What was run

1. `scratch/g5_remediation/freeze_calib_B.py` — calibration under interpretation B on the 20
   calibration sequences (80 frames) using `checkpoints/rhan_head_trained.pt`, with the
   fail-closed `calibration_sequence_ids` guard and `max_iter=200`.
2. Result: T = 0.4385987576976335; guard PASS (20 calibration sequences only; no
   non-calibration frames); artifact written `G5_CALIBRATION_ARTIFACT_FROZEN.json`
   (sha256 `7ff1132c1ccefd1eb792f581c75cbc6529ca2e573ea4230fac9732aa794506ac`).
3. Determinism test (prior): same seed 20261205 run twice → bit-identical bounds (PASS).
4. Tests: preregistration 14 passed; calibration guard 3 passed; bootstrap 23 passed.

## Mutations performed

- Created `G5_CALIBRATION_ARTIFACT_FROZEN.json` (new file).
- Updated `G5_PREREGISTRATION_DRAFT.json` (conventions_approval_record provenance + notes).
- Updated authorization records/registry (owner grant 2026-12-05).
- No modification to frozen manifests, historical artifacts, or trained checkpoints.

## Independent recomputation of headline numbers

- Pilot Δ1 mean 0.344298, LCB 0.2724 (condition 1 passes).
- Pilot Δ2 mean 0.120756, bootstrap LCB 0.041793 (condition 2 fails at pilot n).
- Required n (Δ2) = 2354 (corrected from 1030).
- Float-ties: AP50 = 0.344298 at T ∈ {1, 0.44, 10, 68}.
- Calibration interp B: NLL 0.1531 → 0.0627, Brier 0.0243 → 0.01238, ECE 0.1097 → 0.000735.

## Outstanding before H-7

- Owner-signed amendment record for bootstrap.py change (manifest stale).
- Evaluator-manifest root recomputed: 638458ca8462d04111b9316a02172923f2d5271247f3a9238806b1a094a5dc8c (verified, 29/29 entries).
- Test-suite hash, frame-manifest hash, comparator hash, annotation-root hash: not yet computed
  (no standard definition / no holdout / no comparator artifact); recorded as pending.
- Per-category allocation procedure (written) and crash policy (written).
- Independent recomputation sign-off.
PY