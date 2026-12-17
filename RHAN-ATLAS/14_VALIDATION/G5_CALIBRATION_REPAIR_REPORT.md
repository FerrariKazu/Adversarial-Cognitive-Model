# G5 Calibration Repair Report

**Status:** DEVELOPMENT-ONLY · LABEL SEMANTICS UNRESOLVED · NO H-7/H-8 · NO GIT COMMIT
**Date:** 2026-12-05

## 1. Invalid artifact (preserved, not deleted)

`RHAN-ATLAS/14_VALIDATION/G5_RHAN_CALIBRATION_RESULTS.json` (sha256 4c86cd42...) records T=68.4268528961233, status CALIBRATED, validation_frames 160. **Classified INVALID_FOR_G5_CONFIRMATORY_CALIBRATION.**

Reason: fitted on union of 20 calibration + 20 pilot sequences (160 frames) via generic `split=="validation"` filter; labels were frame-level `has_object=1` (all positive); no NLL/Brier/ECE recorded; no hash/seed/optimizer metadata. Preserved for audit trail.

## 2. Calibration population guard (fixed)

`rhan_atlas/training/detector.py::fit_validation_temperature` now accepts `sequence_ids` + `calibration_sequence_ids` keyword arguments. When membership is supplied, every frame's sequence must be in the calibration set; pilot/training/holdout/unexpected sequences are refused fail-closed. Generic partition filtering alone is no longer sufficient when membership is provided. Tests: `tests/test_rhan_atlas_g5_calibration_guard.py` (3 passed).

## 3. Correct calibration population

20 designated calibration sequences, 80 frames. Excludes all pilot (20 seqs/80 frames), training (100 seqs/788 frames), sealed holdout. Membership table in `G5_POST_TRAINING_AUDIT.json` (`calibration_frame_ids`).

## 4. Label semantics (competing interpretations, owner decision required)

The detector emits 64 queries per frame. A frame-level `has_object` label is inadequate for calibrating 64 query logits. Competing interpretations:

- **A. Per-query IoU threshold (no one-to-one):** label=1 if query's predicted box has IoU>=0.5 with the frame GT. Corrected computation (repo optimizer, max_iter=200): T≈10.08, NLL 1.0247→0.6883, Brier 0.3576→0.2476, ECE 0.3348→0.0063. 2341/5120 positives (45.7%). (Earlier v1 artifact reported 2169 positives / T=1.0; not reproducible with current code/data.)
- **B. One-to-one matching (frozen evaluator):** label=1 if query is in `matched_pred_indices` from `match_detections` (IoU>=0.5, one-to-one, max cardinality then total IoU). Result on current checkpoint: T=0.4409, NLL 0.1531→0.0627, Brier 0.0243→0.0124, ECE 0.1097→0.0007. 65/5120 positives (1.27%).
- **C. Soft IoU target:** label = IoU of matched pred-GT (as in `l_det` objectness_target='iou_soft'). Not yet evaluated.

A and B disagree on both positive rate and temperature. The frozen evaluator defines one-to-one matching (interpretation B) for AP50, but whether calibration should use the same matching or a simpler IoU threshold is not specified by the contract. **Owner decision required before freezing.** No silent selection made.

## 5. Refit status

- Interpretation A refit: T≈10.08, NLL/Brier/ECE improve (exploratory, documented). Float-ties check confirms AP50 invariant under T∈{1,0.44,10,68}.
- Interpretation B refit: T=0.4409, improvement (exploratory, documented).
- Neither is the final calibration artifact. Final refit awaits owner decision on label semantics.
- Reproducible fitting script: `scripts/g5_calibrate_rhan_r2.py` (interpretation B pattern) adapted for current checkpoint; exploratory script `scratch/g5_remediation/calib_interp_B.py`.

## 6. Exploratory calibration artifact

`RHAN-ATLAS/14_VALIDATION/G5_CALIBRATION_RESULTS.json` (sha256 13a969d1...) records both interpretations, metrics, guard fix, and status EXPLORATORY_NOT_CONFIRMATORY. Not a frozen artifact.

## 7. Before/after metrics summary

| Interpretation | T | NLL before→after | Brier before→after | ECE before→after |
|---|---:|---|---|---|
| A (IoU threshold) | 10.0830 | 1.0247→0.6883 | 0.3576→0.2476 | 0.3348→0.0063 |
| B (one-to-one) | 0.4409 | 0.1531→0.0627 | 0.0243→0.0124 | 0.1097→0.0007 |

## 8. Optimizer / provenance gaps

- Optimizer: LBFGS on log_temperature, lr=0.1, max_iter=200 (increased from 50), no bounds. T=68.4269 was NOT a bound artifact.
- No seed recorded for data ordering (manifest order is deterministic).
- No code hash recorded in original artifact (gap).
- These must be recorded before freezing.

## Update 2026-12-05 (follow-up Task 4)

Interpretation A T=1.0 reported earlier was a non-fit (non-convergence at 50 iters). Repo optimizer with max_iter=200 converges to T≈10.08 (NLL 1.0247→0.6883, Brier 0.3576→0.2476, ECE 0.3348→0.0063). At T≈10, mean confidence (~0.451) ≈ positive rate (~0.457); calibrated scores nearly constant, evidence against interp A as a calibration target. v1 artifact (2169 positives) not reproducible; current computation gives 2341. Corrected artifact: `G5_CALIBRATION_RESULTS_v2.json` (sha256 2c23f2b8... field-excluded convention). Original preserved (sha256 cb9f5493...). Float-ties check: AP50 invariant under T∈{1,0.44,10,68}. Label-semantics owner decision (A vs B vs soft-IoU) still pending; interp B recommended if calibration target needed.
