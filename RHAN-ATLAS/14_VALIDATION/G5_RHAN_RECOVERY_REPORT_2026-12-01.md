# G5 RHAN Recovery Report — R2 (2026-12-01)

## Summary

Corrected the confirmed LayerNorm initialization defect in `QueryDetectorHead.reset_parameters`.
Retrained from scratch on the existing 788-frame population. The corrected model learns:
training diagnostics show mean best IoU 0.788 (vs 0.357 defective), 64 distinct boxes per
frame (vs 1), recall@0.5 top-10 = 0.90 (vs 0.15).

## Key Results (ACTUAL)

- New checkpoint: `checkpoints/rhan_head_r2.pt`, hash `11df1f6283f3af98405e09c6de4286112a8717a9166bdcd7e7e3c910314111a7`.
- Training final loss: 0.5963 (15 epochs, AdamW, seed 20261129).
- Calibration temperature: 0.4465 (per-query labels via one-to-one matching); NLL 0.1539→0.0645,
  Brier 0.0243→0.0124, ECE 0.1096→0.0004.
- Diagnostics (200 train frames): mean best IoU 0.788, recall@0.5 top1=0.25, top5=0.795,
  top10=0.90, top64=0.965; 64 distinct boxes/frame; score-IoU Spearman 0.199.

## Boundaries Honored

- No architecture, loss, optimizer, or threshold changes.
- Original defective checkpoint and results preserved.
- Consumed pilot not reused.
- No holdout access, no H-7/H-8, no confirmatory G5, no Git commits.

## Not Run / Blocked

- New pilot feature acquisition and evaluation: BLOCKED (annotation_acquisition authorization
  not recorded). Pilot manifest created: `G5_RHAN_R2_NEW_PILOT_MANIFEST.json` (100 sequences,
  10 per category). Option B compound criteria not evaluated on a fresh pilot.
- Regression tests: `tests/test_rhan_atlas_r2_detector.py` (13 tests, all passing).
