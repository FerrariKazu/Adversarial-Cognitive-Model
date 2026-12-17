# G5 RHAN R2 Fresh Pilot Report — 2026-12-01

## Status

ACTUAL. Development-only evaluation on the reserved fresh pilot. Not confirmatory G5.

## 1. Corrected model

- Checkpoint: `checkpoints/rhan_head_r2.pt`
- SHA-256: `11df1f6283f3af98405e09c6de4286112a8717a9166bdcd7e7e3c910314111a7`
- Training: 788 frames, 99 sequences, 10 categories, 15 epochs, AdamW lr=1e-3, wd=1e-4, batch 32, seed 20261129.
- LayerNorm gains 1.0 / biases 0.0; module-aware init; 13 regression tests pass.

## 2. Frozen comparators

- Comparator A: ADR-016 prior-only detector (`rhan-prior-only-detector/v1`), implementation SHA from `prior_only.implementation_sha256()`.
- Comparator B: DINOv2 prototype flexible detector (dense64), prototypes built from original dev train partition only; no pilot annotations used.
- No retraining, fine-tuning, recalibration, threshold or architecture changes.

## 3. Calibration (frozen, not refit on pilot)

- Temperature T = 0.4464559204976645 (fit on calibration partition only).
- Pilot NLL = 0.065913, Brier = 0.012693, ECE = 0.000897 (n=49,984 candidates, 647 TP).

## 4. Fresh pilot population

- Manifest: `G5_RHAN_R2_NEW_PILOT_MANIFEST.json`, SHA-256 `a4d8ad54c4b66c5b5b12f7fc16e740a763b98b557479de6b2c03bf1705a8a9a8`.
- 100 sequences selected, 10 per category. No overlap with training, calibration, or consumed pilot; no quarantined/ineligible; no holdout.
- Acquired: 99 usable sequences, 781 frames (8 per sequence nominal; 19 empty masks dropped).
- One sandwich sequence (`308_32489_61634`) had all 8 masks empty and was excluded.
- 5 sequences had <8 usable frames (bowl×2: 5, donut: 7, sandwich: 6, vase: 6).
- Dataset root: `data/g5_development/images/` and `data/g5_development/features/`.
- Acquisition manifest: `G5_RHAN_R2_PILOT_ACQUISITION.json`; annotation manifest: `G5_RHAN_R2_PILOT_ANNOTATION_MANIFEST.json`; features: `G5_RHAN_R2_PILOT_FEATURES_MANIFEST.json`.

## 5. Category-balanced macro AP50 (S-02)

| Method | Macro AP50 |
|---|---|
| RHAN R2 | 0.1655 |
| Prior-only | 0.0005 |
| DINOv2 prototype | 0.1440 |

Per-category AP50 (RHAN R2):

| Category | AP50 |
|---|---|
| apple | 0.1026 |
| banana | 0.1486 |
| bottle | 0.2496 |
| bowl | 0.1970 |
| cake | 0.2711 |
| cup | 0.1254 |
| donut | 0.0870 |
| orange | 0.0986 |
| sandwich | 0.2821 |
| vase | 0.0929 |

## 6. RHAN diagnostics on fresh pilot

- Frames evaluated: 781.
- Mean best IoU: 0.6475.
- Top-1 hit rate (IoU≥0.5): 0.0999.
- Recall@0.5: top-1 0.0999, top-5 0.4545, top-10 0.6428, top-64 0.8284.
- Query diversity: 64 distinct boxes/frame (mean).
- Score-IoU Spearman: 0.3055.

## 7. Paired statistical analysis (category-balanced bootstrap, 1,000 resamples, seed 20261129, alpha 0.05)

- Δ1 = RHAN − prior-only: point = 0.1650, LCB95 = 0.1364. **Passes** (>0.10).
- Δ2 = RHAN − DINOv2 prototype: point = 0.0215, LCB95 = −0.0156. **Fails** (>0.10).

Option B compound: **NOT PASSED** (Δ2 LCB95 < +0.10).

Per-category Δ2 (RHAN − DINOv2) shows RHAN ahead on banana, bowl, cake, donut, sandwich; behind on apple, bottle, cup, orange, vase. The prototype baseline is competitive, narrowing the margin.

## 8. Interpretation and limitations

- R2 checkpoint resolves the LayerNorm initialization defect and yields genuine 64-query diversity and strong recall@0.5 (0.64 at top-10, 0.83 at top-64), vs defective checkpoint's 1 distinct box/frame.
- RHAN clears the prior-only comparator by a wide margin (LCB95 0.136 > 0.10).
- RHAN does not clear the DINOv2 prototype flexible detector by the required margin (LCB95 −0.016); the prototype's train-derived visual features are competitive on this population.
- These are development results, not confirmatory G5. No holdout access, no H-7/H-8.
- One pilot sequence unusable (all empty masks); 5 sequences short; reported exactly, no substitution.
- Small-category bootstrap coverage: 9–10 sequences per category; sandwich has 9 usable sequences.
- Sensitivity to bowl/donut holdout populations not separately evaluated here (development scope).

## 9. Boundaries honored

No checkpoint modification, no retraining on pilot, no hyperparameter tuning, no architecture/loss/threshold changes, no S-02/S-09/alpha/margin changes, no holdout access, no H-7/H-8, no confirmatory G5, no Git commits.
PY