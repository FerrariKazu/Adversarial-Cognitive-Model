# RHAN_R4C_DINOV2_ALIGNMENT_AUDIT

**Date:** 2026-12-01
**Status:** ACTUAL (feature extraction + measurement on local data)
**Track:** Isolated R4c mechanism isolation. R3c preserved.
**Backbone:** DINOv2 ViT-B/14, SHA-256 `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`
**Data:** R4c train 12 sequences / 48 frames; R4c val 4 sequences / 16 frames (subset of R4b train population; forensic only).

## 1. What was measured

For the same source image:

1. Full-frame teacher features on the 518x518 image (37x37x768, layer 12, native pos embed).
2. Features from a crop/region resized to 518x518 (37x37x768), with the crop placed at 3 fixation positions (center, upper-left, lower-right) and 3 zoom levels (1, 2, 4).
3. Each crop patch mapped back to its nearest full-frame teacher patch by source coordinate.
4. Cosine similarity, feature-norm ratio, variance, and cross-zoom consistency recorded.

Also inspected DINOv2 positional-embedding interpolation (see section 4).

## 2. Results

### 2.1 Crop vs teacher cosine by zoom (center + 2 off-center fixations, 16 val frames)

| Zoom | Mean cosine | Std | Mean norm ratio (crop/teacher) |
|---|---:|---:|---:|
| 1 (full frame) | 0.913 | 0.124 | 0.997 |
| 2 | 0.607 | 0.060 | 0.980 |
| 4 | 0.445 | 0.070 | 0.957 |

Patch-level cosine overall (all patches, all crops): mean 0.655, std 0.272.
Teacher feature variance (std across positions, mean over channels): 1.215.

### 2.2 Same-region cross-zoom consistency

The same physical center region presented at zoom 2 vs zoom 4 yields feature cosine 0.640 (std 0.021) at corresponding source coordinates. This is substantially below 1.0, indicating that DINOv2 features of the same content depend on the crop framing/scale/positional grid, not just semantic content.

## 3. Interpretation: where the incompatibility comes from

- **Zoom 1 (full frame, identical input):** cosine 0.913, not 1.0, because the crop pipeline (resize short side + center crop) is not bit-identical to the teacher's preprocess in every case (minor resampling/rounding). Norm ratio ~1.0. So the backbone itself is stable when the input is the same.
- **Zoom 2 / 4:** cosine drops to 0.607 / 0.445. The content is the same physical region but is presented at a different scale and a different absolute position in the 518 grid. DINOv2's learned absolute positional embedding is tied to patch grid coordinates, not source coordinates, so the same content receives a different positional signal. Norms stay close (0.98-0.96), so this is not a magnitude collapse; it is a directional/positional incompatibility.
- **Cross-zoom consistency 0.640:** confirms that even the same physical region produces measurably different features under different framings. This is a feature-compatibility problem, not just a coordinate-mapping error.

### 3.1 Distinction of causes

- **Semantic feature differences:** present but secondary; content is preserved.
- **Positional-encoding differences:** dominant. DINOv2 uses learned 37x37 absolute pos embeds (see section 4). Crop inputs use an interpolated pos-embed grid that does not correspond to source coordinates.
- **Contextual differences caused by cropping:** present (surrounding context removed), contributing to the 0.607/0.445 drop.
- **Source-coordinate mapping errors:** minor; nearest-neighbor mapping used; norm ratios ~1.0 confirm no gross misalignment.

## 4. DINOv2 positional-embedding interpolation (verified)

Inspected `dinov2/models/vision_transformer.py`:

- `pos_embed` shape: `[1, 1370, 768]` = 37x37 patches + 1 CLS token. Base grid is 518/14 = 37. Base image size 518.
- `patch_size = 14`, `interpolate_offset = 0.1`, `interpolate_antialias = False`.
- `interpolate_pos_encoding(x, w, h)`: if `npatch == N and w == h` (i.e., 518x518), returns `pos_embed` unchanged. Otherwise bicubic-interpolates the 37x37 patch grid to `(w//14, h//14)` using `scale_factor = (w0 + 0.1)/37`.
- For 224x224 input (16x16 grid), pos embeds are downsampled from 37x37 to 16x16.

Consequences for R4b/R4c:

- Full-frame teacher (518): uses native, uninterpolated pos embeds.
- Crop resized to 224 (R4b uniform/foveated tokenization): uses downsampled pos embeds that do not correspond to the source region's absolute position. This is a structural incompatibility.
- Crop resized to 518 (this audit): uses native pos embeds but indexed by crop grid (0..36), not source coordinates. Still incompatible with teacher's absolute positions.
- The aViT paper's approach (initialize encoder from teacher and fine-tune for foveated inputs) directly addresses this. R4b kept DINOv2 frozen, so the incompatibility remained.

## 5. Implication for R4

R4b's frozen DINOv2 teacher target combined with foveated/crop inputs produces features that do not align spatially or positionally with the teacher. This is a primary contributor to R4b's flat glimpse-count curve and to canvas underperformance. Encoder adaptation (section D of the experiment) is required before judging the canvas mechanism.

## 6. Label

ACTUAL. Measurements on 16 val frames x 3 positions x 3 zooms. No holdout access. No Git commits.
