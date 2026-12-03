# G5 RHAN R3 Development Report

**Date:** 2026-12-01
**Status:** DEVELOPMENT EVIDENCE (not confirmatory G5)
**Candidate selected:** R3c — IoU-soft objectness supervision

## 1. R2 baseline (immutable)

- R2 checkpoint SHA-256: `11df1f6283f3af98405e09c6de4286112a8717a9166bdcd7e7e3c910314111a7`
- R2 fresh pilot: RHAN AP50 0.1655, DINOv2 0.1440, prior-only 0.0005.
- Δ1 LCB95: +0.1364 (PASS); Δ2 LCB95: −0.0156 (FAIL). Option B not passed.
- R2 pilot is consumed and not reused for tuning.

## 2. Development populations

- New model-selection manifest: `G5_R3_MODEL_SELECTION_MANIFEST.json` (content hash `dd6c8e6e5147c457c4d0d8bc90429c5f374662bac596568eb7f93bce44387591`), 20 sequences (2 per category), carved from existing development train sequences with features+annotations.
- Training set after carve-out: 79 sequences, 631 frames.
- Calibration partition: preserved (20 sequences, 80 frames).
- Future independent pilot reserved: `G5_RHAN_R3_FUTURE_PILOT_MANIFEST.json` (hash `281278fca6f5b3e2e68ae82ac391f2bbcdf016887ab72a9350c2da52c383a0fc`), 100 sequences, 10/category, not acquired, untouched.

## 3. R2 detector investigation (actual)

Diagnostics on 200 train frames (`G5_RHAN_R2_DIAGNOSTICS.json`):
- R2 mean best IoU 0.788; recall@0.5 top1 0.25, top5 0.795, top10 0.90, top64 0.965; distinct boxes/frame 64; spearman 0.199.
- R3c diagnostics (`G5_RHAN_R3_DIAGNOSTICS.json`): mean best IoU 0.855; recall@0.5 top1 0.715, top5 0.87, top10 0.905, top64 0.965; distinct boxes/frame 64; spearman −0.031. Box quality improved; global score–IoU correlation remains weak (score std per frame 0.0057), indicating ranking is still a limitation.

## 4. Controlled experiments (actual)

Candidates trained on held-out train set (631 frames), evaluated on 20-sequence model-selection set:

| Candidate | Change | Model-sel AP50 |
|---|---|---|
| rhan_r3b | R2 recipe, held-out (honest baseline) | 0.2122 |
| rhan_r3 (R3a) | IoU-aware Hungarian cost + cosine + 20ep | 0.1778 |
| rhan_r3c | R2 matching + IoU-soft objectness + cosine + 20ep | 0.3336 |
| prior-only | ADR-016 | 0.0000 |
| DINOv2 prototype | dense tile prototype | 0.1798 |

R2 (in-sample, trained on model-sel seqs) scored 0.3987 and is not a fair held-out comparison.

R3c is the best held-out candidate and exceeds DINOv2 on the model-selection set (0.3336 vs 0.1798).

## 5. Calibration (actual)

R3c on calibration partition (80 frames, 5120 queries, 58 positives):
- Temperature T = 0.45552220545860117.
- NLL 0.1428 → 0.0596; Brier 0.0216 → 0.0111; ECE 0.1024 → 0.00019.

## 6. Frozen candidate

- Checkpoint: `checkpoints/rhan_head_r3c.pt`, SHA-256 `e9fb543084e3f602a8858f093166337d47eb4068199ac0e8f4236026da444f6c`.
- Provenance: `G5_RHAN_R3_CHECKPOINT_PROVENANCE.json`.
- Reload equality verified true.

## 7. Future pilot

Reserved, not acquired: `G5_RHAN_R3_FUTURE_PILOT_MANIFEST.json` (100 sequences, 10/category). Evaluation of R3 vs Option B on this pilot is NOT RUN pending acquisition and feature extraction.

## 8. Remaining limitations

- Ranking/global score–IoU correlation remains weak (spearman −0.03) despite high box quality; objectness scores are near-uniform.
- Model-selection set is small (20 sequences) and may be noisy.
- Future pilot acquisition and Option B evaluation not yet executed.
- No holdout access, no confirmatory G5.