# RHAN R4d — Uniform-Crop Matched Comparison

Status: **ACTUAL** (executed 2026-12-01, script `scripts/r4d_uniform_matched.py`).

## Setup
- Tokenization: uniform crops (1/2/4 zoom) replacing foveated glimpses.
- Data: R4b train population (16 seqs), split 12 train / 4 val, sequence-disjoint; 3 seeds (20261204/05/06) with shuffled splits. 48 train / 16 val frames per seed.
- Backbone: frozen DINOv2 ViT-B/14 (SHA-256 `0b8b82f8...8c73`), layer 12, 37x37x768; standardization from train teachers.
- Training: 4 epochs canvas, 2 epochs LoRA encoder (rank 4), seed 20261204 base; LR 1e-3 canvas / 1e-4 LoRA.
- Methods: direct scatter (uniform nearest), residual canvas, gated canvas, gated+LoRA encoder, gated+scene-PE (rotary).

## Results (mean across 3 seeds)
| Method | cos@1 | cos@4 | gain | obs MSE @1 | obs MSE @4 | gain |
|---|---|---|---|---|---|---|
| direct_scatter | 0.508 | 0.571 | +0.063 | 1.940 | 1.863 | -0.077 |
| residual_canvas | 0.328 | 0.326 | -0.002 | 2.746 | 2.740 | -0.006 |
| gated_canvas | 0.421 | 0.409 | -0.012 | 2.567 | 2.576 | +0.009 |
| gated_canvas_lora | 0.400 | 0.371 | -0.029 | 2.643 | 2.699 | +0.056 |
| gated_canvas_scene_pe | 0.410 | 0.408 | -0.002 | 2.599 | 2.582 | -0.017 |

## Interpretation
- Direct scatter on uniform crops shows reproducible glimpse-count gain (+0.063 cos, -0.077 obs MSE) across all 3 seeds.
- No learned canvas shows glimpse-count gain; gated is best learned (cos ~0.41) but flat/degrading with more glimpses.
- LoRA encoder adaptation made results worse (cos 0.400→0.371, +0.056 obs MSE), contrary to R4c's +0.012 alignment gain; likely overfit on 8-frame adaptation and standardization mismatch.
- Scene-coordinate rotary PE ≈ sinusoidal PE (difference ~0.002); PE not dominant, consistent with R4c.

## Decision
- Do **not** proceed to detection integration. Compound criterion (LCB95 Δ1>0.10 AND Δ2>0.10) unmet for learned models.
- Direct scatter remains the only mechanism with verified accumulation; learned memory write (gated/residual) does not accumulate under current training.
- Independent held-out replication not possible: no unused development sequences remain (R4 consumed 80, R4b consumed remaining 20); new acquisition required before any independent claim.

## Recommended next (not executed)
1. Acquire new development sequences (`g5_acquire_development_images.py`) for a true independent replication set.
2. Investigate why gated write does not accumulate: longer training, per-glimpse reconstruction loss weighting, or capacity increase (kept small per scope).
3. Re-evaluate LoRA with more adaptation frames / lower LR before combining with canvas.
4. Keep direct scatter as the reference accumulation baseline.
