# G5 Dev-Pilot Expansion — Execution Status (Phase B)

**Status:** `AUTHORIZED_NOT_EXECUTED`
**Date:** 2026-12-05
**Authorization:** `G5_DEV_DATA_EXPANSION_AUTHORIZATION_RECORDS.json` (granted 2026-12-05, approver Youssef Mekky, signature "Mekky provided"); `G5_AUTHORIZATION_REGISTRY.json` (data_use, storage, dataset_licensing granted).

## What is complete (mechanical / in-repo)

- Authorization records: granted (data use, storage, dataset licensing).
- Allocation procedure: written (`G5_ALLOCATION_PROCEDURE.md`).
- Decision rule + crash policy: written (`G5_DEV_PILOT_EXPANSION_DECISION_RULE.md`).
- Non-mutating dry run: completed (`G5_DRY_RUN_REPORT.md`).
- Independent recomputation: completed (headline numbers independently recomputed).
- Calibration artifact (interp B): frozen (`G5_CALIBRATION_ARTIFACT_FROZEN.json`).
- Frozen checkpoint: `fb3620e20a174adeabf528746db5b3e0f70a180eed76cafdc0c1d1bc8eff27ab` (on-disk authoritative).

## What is NOT done (requires data access + compute)

1. **Acquisition of ≥100 new CO3D sequences (≥10/category)** from the dev pool under the granted authorization.
2. **Feature extraction + inference** for RHAN and both comparators (prior-only, DINOv2 prototype) on the new sequences, using the frozen checkpoint and frozen calibration artifact.
3. **Application of the pre-specified decision rule** (Δ2 clearly <0.10 → don't spend holdout; comfortably >~0.15 → proceed with 316; in between → expand confirmatory population).
4. **Recording of expansion results** and go/no-go decision.

These steps cannot be performed in this repository environment: they require (a) access to the CO3D v2 image/annotation data under the granted license, (b) GPU compute for inference, and (c) the expanded dev training split (~800 frames) which is not present in-repo. No fabricated results have been recorded.

## Decision rule (pre-specified, unchanged)

- Δ2 clearly below 0.10 → do not spend holdout.
- Δ2 comfortably above ~0.15 → proceed with 316.
- In between → expand confirmatory population.
- Crash policy: case-dependent (see `G5_DEV_PILOT_EXPANSION_DECISION_RULE.md`).

## Next steps (owner action)

1. Execute acquisition + inference in the authorized compute environment.
2. Apply the decision rule and record results.
3. Feed outcome into H-7 freeze decision (Phase A).

**No holdout opened. No Git commit. G5 remains NOT RUN.**