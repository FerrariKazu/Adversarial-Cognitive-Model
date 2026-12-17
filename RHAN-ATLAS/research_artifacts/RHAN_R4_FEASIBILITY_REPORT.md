# RHAN_R4_FEASIBILITY_REPORT

**Date:** 2026-12-01
**Track:** Isolated R4 development research. R3c preserved.

## 1. Objective

Test whether a minimal foveated evidence encoder + persistent spatial canvas can
reconstruct the full-frame DINOv2 teacher representation (8x8 tile features) from
a small number of glimpses, as a precursor to detection experiments.

## 2. Prototype implementation

- Script: `scripts/r4_feasibility_prototype.py`
- Teacher: frozen DINOv2 ViT-B/14 (SHA-256 `0b8b82f8...8c73`), layer 12.
- Target: 8x8 tile-pooled features (64 x 768), matching R3c's representation.
- Canvas: 8x8 grid, D=128, read/write cross-attention + self-attention over glimpse tokens + RMSNorm.
- Glimpse: crop at (fx,fy) with zoom in {1,2,4}, resize to 224x224 -> 16x16=256 tokens.
- Training: 60 frames (unused dev seqs), 8 epochs, Adam lr 1e-3, random glimpse positions, 4 glimpses/frame.
- Eval: 20 frames, 1/2/4 glimpses.
- Baselines: static single glimpse; whole-frame teacher (upper bound, MSE 0).

## 3. Results

See `RHAN_R4_FEATURE_RECONSTRUCTION_RESULTS.json`.

| Configuration | MSE (mean) | Cosine (mean) |
|---|---|---|
| Whole-frame teacher (upper bound) | 0.0000 | 1.0000 |
| Canvas, 1 glimpse | 1.4940 | 0.4501 |
| Canvas, 2 glimpses | 1.4973 | 0.4487 |
| Canvas, 4 glimpses | 1.5090 | 0.4448 |
| Static single glimpse | 1.5074 | 0.4426 |

Train loss: 1.607 -> 1.312 over 8 epochs.

## 4. Interpretation

- The canvas reconstructs teacher features at cosine ~0.44-0.45; substantial gap
  to the teacher (1.0). The read/write canvas as implemented does not yet recover
  fine spatial detail.
- More glimpses did not improve reconstruction (slight degradation). Likely causes:
  (a) weak positional encoding (sinusoidal over canvas coords, no scale-aware
  binding), (b) write as simple residual cross-attention may overwrite/blur,
  (c) insufficient capacity/training (D=128, 8 epochs, 60 frames).
- This is an honest negative feasibility signal: feature reconstruction alone does
  not demonstrate advantage; further work needed before detection experiments.

## 5. Recommended next experiment

1. Improve positional encoding: scale-aware 2D RoPE binding glimpse tokens to canvas
   coordinates (DINOv2/14-derived wavelengths).
2. Increase capacity (D=256, 16x16 canvas) and training (more frames/epochs, LoRA
   option for backbone).
3. Add a per-glimpse reconstruction loss and a coverage/entropy term to encourage
   information accumulation.
4. Only then connect canvas to R3c-compatible 64-query decoder and measure
   detection vs glimpse count.
5. Audit CO3D camera geometry before any cross-frame canvas claim.

## 6. Boundaries respected

- R3c checkpoint untouched.
- No consumed R3 pilot used for tuning (used 100 previously unused sequences).
- No ADR-016/Option B/S-02 changes.
- No holdout access, no H-7/H-8, no confirmatory G5, no Git commits.