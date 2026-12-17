# RHAN_R4B_PROTOTYPE_AUDIT

**Date:** 2026-12-01
**Status:** ACTUAL (code inspection of `scripts/r4_feasibility_prototype.py`)
**Track:** Isolated R4b development research. R3c preserved.

## 1. Source inspected

`scripts/r4_feasibility_prototype.py` (the initial R4 feasibility prototype). All findings below are from direct code inspection, not from the architecture description.

## 2. Teacher target

- Backbone: frozen DINOv2 ViT-B/14, layer 12 (`get_intermediate_layers(n=(11,), ...)`).
- Input: 518x518 center-cropped frame (short side 518, bicubic, center crop).
- Patch grid: 37x37 = 1369 tokens of dim 768.
- **Target is NOT native 37x37.** `tile_pool_patchgrid` pools the 37x37 patch grid into an 8x8 grid (64 tokens) using fractional row/col masks. Target shape: `(64, 768)` = 8x8 tile features.
- This is the methodological gap R4b addresses: the prototype reconstructs the already-compressed 8x8 R3c representation, not the spatial detail R4 exists to recover.

## 3. Feature normalization

- **No standardization at all.** Targets are raw DINOv2 features (float32). Reconstruction loss is raw MSE between decoder output and raw teacher features. No per-position or per-channel standardization.
- Image-level normalization is ImageNet mean/std on pixels; features are unnormalized DINOv2 outputs.

## 4. Reconstruction loss placement

- Loss is computed **once per training step, after all glimpses**, on the final canvas state only (`F.mse_loss(recon, target)` where `recon = forward_glimpses(...)`). There is **no per-glimpse (intermediate) reconstruction loss**. The `forward_glimpses` does not return intermediate states in the prototype.
- Consequently the canvas is never directly supervised to improve after each glimpse; only the final state is supervised.

## 5. Spatial positions

- Canvas: 8x8 grid (64 slots), D=128. Canvas slots have a fixed 2D sinusoidal PE (canvas-coordinate, based on slot row/col). Canvas PE is added to `canvas_init` at start.
- Glimpse tokens: 256 tokens (16x16 from a 224 crop). Each token's position is mapped from crop pixel coords to canvas coords via the crop extent, then a sinusoidal PE over canvas coords is added. **Scale is not encoded**: the PE uses the same wavelength for all zooms; a 2x-zoom token and a 1x token at the same canvas location get identical PE. Token-scale metadata is absent.
- The mapping from glimpse patch to canvas coordinate is approximate (linear within extent) and does not account for the DINOv2 internal PE (which is 37x37-grid; crops reuse the 16x16 prefix). Scene-relative vs crop-relative: the code does map to frame coords via extent, so positions are scene-relative in the canvas PE, but the DINOv2 features themselves carry crop-relative internal PE. This mismatch is a documented limitation.

## 6. Canvas accumulation (write behavior)

- Sequence per glimpse: read (glimpse cross-attends canvas), self-attention over glimpse tokens, write (canvas cross-attends glimpse tokens, residual add), RMSNorm.
- Write is a residual cross-attention addition: `canvas = canvas + write_attn(canvas, gtoks, gtoks)` then RMSNorm. **There is no explicit overwrite protection or provenance; later glimpses can overwrite/blur earlier writes via the residual.** No gating or decay. This is a plausible cause of the observed non-monotonic glimpse effect.
- Canvas self-attention is absent (per paper efficiency), so canvas slots do not interact except via writes.

## 7. Evaluation averaging

- Evaluation computes cosine/MSE over **all 64 canvas slots (observed + unobserved) jointly**, with no split. Unobserved regions (not covered by any glimpse) are averaged together with observed ones, masking whether glimpses help where they look. This is a second methodological gap R4b fixes.

## 8. Other findings

- Glimpse plan: first glimpse is always a whole-frame peripheral (zoom 1, extent whole frame) + (n-1) random foveal glimpses at zooms {1,2,4}. Training uses 4 glimpses/frame; eval tests 1,2,4.
- Glimpse features are precomputed with frozen DINOv2 (no gradient through backbone).
- Static-single-glimpse baseline uses a center zoom-2 crop fed to the same canvas (1 glimpse).
- No LoRA, no learned policy, no detection metric.
- Train/eval split: 60/20 frames from 80 previously-unused sequences (1 frame per sequence).

## 9. Summary of gaps R4b must fix

1. Target resolution: 8x8 pooled -> native 37x37.
2. Standardization: none -> per-position per-channel z-score from train.
3. Loss placement: final only -> after every glimpse.
4. Evaluation: pooled slots -> observed/unobserved split + distance-from-fixation.
5. Scale encoding: absent -> explicit scale metadata + scale-aware PE.
6. Tokenization: crop-and-resize assumed -> foveated variable-scale alternative tested.
7. Canvas capacity: evaluate D=128 and D=256 at native 37x37.

## 10. Label

All statements above are ACTUAL (direct code inspection). No inference from architecture description.