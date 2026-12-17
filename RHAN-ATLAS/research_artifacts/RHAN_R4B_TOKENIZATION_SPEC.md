# RHAN_R4B_TOKENIZATION_SPEC

**Date:** 2026-12-01
**Status:** ACTUAL (implemented in `scripts/r4b_native_reconstruction.py`)
**Track:** Isolated R4b development research. R3c preserved.

## 1. Common contract

All glimpse tokenizers produce, per glimpse:
- `pg`: (16, 16, 768) DINOv2 patch features (256 tokens).
- `scene_x`, `scene_y`: (256,) float32 in [0,1] (normalized frame coords of each token center).
- `scale`: (256,) float32 (source-region size per token, normalized frame units).

These are fed to the canvas/no-canvas models, which project 768->D and add positional + scale embeddings.

## 2. Mode A — Uniform crop-and-resize (original R4 method, retained as baseline)

- Crop a square region of side `FRAME/zoom` centered at fixation (clamped to frame).
- Resize crop to 224x224 (bicubic), ImageNet-normalize, DINOv2 forward -> 16x16 tokens.
- Scene coords: linear map within crop extent: `scene_x = x0 + (i+0.5)/16 * (x1-x0)`.
- Scale: constant `(x1-x0)/16` for all tokens.
- DINOv2 internal PE: 16x16 prefix of the 37x37 learned absolute PE (crop-relative). Canvas PE is scene-relative (added separately). **DINOv2's internal PE is not scene-relative; this mismatch is retained and documented.**

## 3. Mode B — Foveated (radial scale gradient)

- Build a 224x224 output by sampling the source frame with a radial scale gradient:
  - Eccentricity `e` in [0,1] (corner-normalized).
  - Scale factor `k = 1 + (Z-1)*e`, `Z = zoom*2` (periphery expands).
  - Source coord = fixation + output_offset * (0.5/zoom) * k, clamped to [0,1].
  - Sample via bilinear grid_sample (border padding).
- DINOv2 forward on the foveated 224x224 image -> 16x16 tokens.
- Scene coords: per-token mean of sampled source coords over each 14x14 block.
- Scale: per-token mean of `0.5/zoom * k` over each block (source footprint).
- Properties: fine sampling at center (small footprint), coarser in periphery (large footprint); fixed 256-token DINOv2 input; explicit scene coords and scale; no crop resize distortion of the foveal center.

## 4. Positional encoding

- DINOv2 internal absolute PE (37x37) is used as-is during feature extraction and is **not** scene-relative; it cannot carry canvas coordinates. R4b does not modify the backbone.
- Canvas/glimpse PE is separate: sinusoidal over scene coords (x,y) scaled to the 37-grid, plus a learned-ish scale embedding (linear 1->D) added to each glimpse token. This binds glimpse tokens to canvas positions and records source scale.
- Canvas slot PE is fixed 2D sinusoidal over slot (row,col).

## 5. Comparison

- Mode A vs Mode B are compared in `RHAN_R4B_RECONSTRUCTION_RESULTS.json` / `RHAN_R4B_ABLATION_RESULTS.json` under identical images, glimpse plans (same fixation/zoom), and teacher targets.
- Result (cosine, 4 glimpses, D=128): uniform 0.3761, foveated 0.3629. Uniform crop-and-resize slightly better in this modest run; foveated did not improve reconstruction. See execution report for interpretation.

## 6. Label

Implementation is ACTUAL and executed. No fixture.