# G5 RHAN R3c Fresh Pilot Report — 2026-12-01

## Status

ACTUAL. Development-only evaluation on the reserved future pilot. Not confirmatory G5.

## 1. Selected candidate

- Checkpoint: `checkpoints/rhan_head_r3c.pt`
- Checkpoint content hash: `e9fb543084e3f602a8858f093166337d47eb4068199ac0e8f4236026da444f6c`
- Training: 631 frames, 79 sequences (10 categories), 20 epochs, AdamW lr=1e-3, wd=1e-4, batch 32, seed 20261202, cosine LR, cost_mode=r2, objectness_target=iou_soft.
- Model-selection AP50 (held-out): R3c 0.3336 vs DINOv2 0.1798 vs prior 0.0000.
- Calibration temperature T = 0.45552220545860117.

## 2. Experimental separation (verified)

Sequence-level disjointness verified among all populations:

- R3 training: 79 sequences (dev train excluding 20 model-selection).
- R3 model selection: 20 sequences (2/category).
- Calibration: 20 sequences (dev calibration).
- Original consumed pilot: 20 sequences (dev pilot).
- R2 fresh pilot: 100 sequences.
- Future R3 independent pilot: 100 sequences.
- Confirmatory holdout: 289 sequences.

All pairwise intersections = 0. No quarantined sequences (`120_14058_28338`, `12_104_640`) included. No known same-object leakage across splits. Holdout plaintext not accessed.

## 3. DINOv2 prototype provenance (audited)

Comparator B was rebuilt using only the 79 R3 training sequences. The 20 model-selection sequences were excluded from prototype construction (verified: 20 model-selection sequences present in the dev train partition but skipped). 79 training sequences, ~631 frames contributed. No pilot or holdout annotations used. Prototype artifact hash: `c9fa32d8d3c924ff2d0dbb12aae0aa44bc51bcb4ce289b4e727fe71276c6aa25`. Comparator A (ADR-016 prior-only) unchanged.

## 4. R3c ranking diagnostics (reconciled)

Reported combination (on 200 dev train frames, raw sigmoid): top-1 recall 0.715, score-IoU Spearman −0.031.

Reproduction findings:
- The reported Spearman is a **global** aggregation (all 64 queries × frames pooled) on a mixed 200-frame sample. It is confounded by between-frame score baselines and does not measure within-frame ranking.
- Per-frame mean Spearman: +0.039 on model-selection frames (n=157), +0.307 on R3 training frames (n=631). Median per-frame Spearman +0.168 / +0.366.
- Score representation (raw sigmoid vs. calibrated T=0.4555) does not change Spearman (monotonic transform).
- On the fresh pilot: global Spearman −0.002, per-frame mean Spearman +0.042, median +0.006. Top-1 hit rate 0.296, mean best IoU 0.566.
- Conclusion: the negative global Spearman is a reporting/aggregation artifact. Within-frame score ranking is weakly positive but not strong; scores remain near-uniform (std ≈ 0.013 on dev). No calculation error in IoU matching itself (query box vs. GT box, IoU≥0.5). No tuning was performed.

## 5. Frozen evaluation inputs

- RHAN: R3c checkpoint + config (content hash above).
- Comparator A: ADR-016 prior-only detector (implementation hash `594efbd2…c2a0ec`).
- Comparator B: verified training-only DINOv2 prototype (hash above).
- Calibration: T = 0.45552220545860117, fit on calibration partition only.
- Evaluator: existing frozen evaluator + S-02 bootstrap.
- Freeze record: `G5_R3C_COMPARATOR_FREEZE.json`.

No retraining, recalibration, threshold changes, or hyperparameter selection on pilot.

## 6. Fresh pilot population

- Manifest: `G5_RHAN_R3_FUTURE_PILOT_MANIFEST.json`, SHA-256 `281278fca6f5b3e2e68ae82ac391f2bbcdf016887ab72a9350c2da52c383a0fc`.
- 100 sequences selected, 10 per category. No overlap with training, calibration, model-selection, R2 pilot, or holdout; no quarantined/ineligible; no holdout.
- Acquired: 100 sequences, 800 fetched frames, 790 usable frames (10 empty masks dropped). No acquisition failures.
- One sandwich sequence (`254_27367_55531`) had all 8 masks empty → 0 usable frames; excluded from evaluation (not substituted).
- One cup sequence (`20_775_1929`) had 2 empty masks → 6 usable frames.
- All 10 categories represented; 99 usable sequences.
- Acquisition manifest: `G5_R3C_PILOT_ACQUISITION.json`; annotation: `G5_R3C_PILOT_ANNOTATION_MANIFEST.json`; features: `G5_R3C_PILOT_FEATURES_MANIFEST.json` (790 frames, 0 failures).

## 7. Category-balanced macro AP50 (S-02)

| Method | Macro AP50 |
|---|---|
| RHAN R3c | 0.2239 |
| Prior-only | 0.0005 |
| DINOv2 prototype | 0.1251 |

Per-category AP50 (RHAN R3c):

| Category | AP50 |
|---|---|
| apple | 0.0290 |
| banana | 0.0528 |
| bottle | 0.2002 |
| bowl | 0.3893 |
| cake | 0.4245 |
| cup | 0.2043 |
| donut | 0.1850 |
| orange | 0.1217 |
| sandwich | 0.2994 |
| vase | 0.3330 |

## 8. RHAN diagnostics on fresh pilot

- Frames evaluated: 790.
- Mean best IoU: 0.5656.
- Top-1 hit rate (IoU≥0.5): 0.2962.
- Recall@0.5: top-1 0.2987, top-5 0.4228, top-10 0.4848, top-64 0.6633.
- Query diversity: 64 distinct boxes/frame (mean).
- Score-IoU Spearman (global): −0.0022; per-frame mean +0.042.

## 9. Calibration (frozen, not refit on pilot)

- Temperature T = 0.45552220545860117.
- Pilot NLL = 0.056364, Brier = 0.010225, ECE = 0.000933 (n=50,560 candidates, 524 TP).

## 10. Paired statistical analysis (category-balanced bootstrap, 1,000 resamples, seed 20261129, alpha 0.05)

- Δ1 = RHAN − prior-only: point = 0.2234, LCB95 = 0.1797. **Passes** (>0.10).
- Δ2 = RHAN − DINOv2 prototype: point = 0.0988, LCB95 = 0.0532. **Fails** (>0.10).

Per-category Δ2 (RHAN − DINOv2) shows RHAN ahead on bottle, bowl, cake, donut, sandwich, vase; behind on apple, banana, cup, orange.

Option B compound: **NOT PASSED** (Δ2 LCB95 < +0.10).

## 11. Interpretation and limitations

- R3c clears the prior-only comparator by a wide margin (LCB95 0.180 > 0.10).
- R3c does not clear the DINOv2 prototype flexible detector by the required margin (LCB95 0.053 < 0.10). The prototype's train-derived visual features remain competitive; R3c improves over R2 (Δ2 LCB −0.016 → +0.053) but falls short of the +0.10 margin.
- Score ranking remains weak; objectness scores are near-uniform. Candidate box quality (mean best IoU 0.566) is decent but top-1 selection is poor (0.296).
- These are development results, not confirmatory G5. No holdout access, no H-7/H-8.
- One pilot sequence unusable (all empty masks); one short; reported exactly, no substitution.

## 12. Boundaries honored

No checkpoint modification, no retraining on pilot, no hyperparameter tuning, no architecture/loss/threshold changes, no S-02/S-09/alpha/margin changes, no holdout access, no H-7/H-8, no confirmatory G5, no Git commits. Pilot consumed after evaluation.