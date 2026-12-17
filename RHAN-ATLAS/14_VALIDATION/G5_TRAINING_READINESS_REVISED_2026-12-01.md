# G5 Training Readiness — Revised (2026-12-01)

**Status:** DRY_RUN_READY_NOT_TRAINED (unchanged) · **No training performed**
**Companion:** `G5_TRAINING_READINESS.json` (original, unchanged)

## Current state (unchanged)

| Field | Value |
|---|---|
| Status | `DRY_RUN_READY_NOT_TRAINED` |
| Gate | open; dry-run ready; not trained |
| Train frames | 76 |
| Validation frames | 160 |
| Sequences | 59 |
| Categories | 10 |
| Head | 64 queries, 504,837 params; deterministic forward; checkpoint hash `c50d9dccc…`; round-trip identical |
| Calibration | not fitted; guard refuses non-validation |
| D-10 gate | confirmed in force |

## Blockers for training

1. 76-frame train split inadequate for defensible training.
2. Expanded dev supervision not acquired (authorizations pending signature).
3. Comparator not frozen (implementation audit pending).
4. H-0/H-1…H-4 prerequisites: **COMPLETED** (H-0 owner-signed and verified; H-1 reserved; H-2 completed incl. Amendment 01; H-3 sealed and verified; H-4 encrypted custody receipt + custodian countersignature). Historical `frozen:false` marker preserved in `G5_H0_FREEZE_CANDIDATE.json`; signed evidence recorded detached.

## Expected after authorized expansion (~800 train frames, 10 seq/cat)

- Train frames increase ~10×, supporting defensible training of the RHAN head and comparator.
- Category balance improves per-category variance estimates for S-02.
- Prototype coverage: all 10 categories retain train-partition prototypes (hardened).
- Training-readiness gate re-run with adequate frame counts; readiness moves from
  `DRY_RUN_READY_NOT_TRAINED` toward `TRAINABLE` only after authorization + acquisition + freeze.
- No claim of trained-model performance; readiness is a precondition, not evidence.

## D-10 scope (unchanged)

D-10 remains in force within its existing scope. Expansion confined to development training
split; no holdout data used for training, calibration, model selection or tuning. Holdout
source options and OD-D14 decisions unchanged.

## No training, calibration, H-7, H-8, or confirmatory evaluation performed.