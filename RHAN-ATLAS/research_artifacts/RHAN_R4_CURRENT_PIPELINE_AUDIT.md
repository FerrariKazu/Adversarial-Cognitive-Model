# RHAN_R4_CURRENT_PIPELINE_AUDIT

**Date:** 2026-12-01
**Scope:** Inspect the actual R3c implementation and DINOv2 ViT-B/14 geometry.

## 1. Exact visual input representation

- Source images: CO3D-derived frames, RGB JPEG, variable resolution.
- R3c feature extraction (`scripts/g5_extract_pilot_features_r3c.py`):
  - Resize so short side = 518 (bicubic), center-crop 518x518.
  - ImageNet normalize (mean 0.485/0.456/0.406, std 0.229/0.224/0.225).
  - DINOv2 ViT-B/14, layer 12 (0-based block 11), `get_intermediate_layers(n=(11,), reshape=False, return_class_token=True)`.
  - Patch tokens: 37x37 = 1369 tokens of dim 768.
  - `tile_pool`: pool patch tokens into an 8x8 grid of 64 tile features (768-dim) using fractional row/col masks over the 37x37 grid.
  - Stored: `cls (768,)` + `tile_features (64, 768)` as compressed npz.
- Wave 3 `VisualEncoder` (`rhan_atlas/perception/encoder.py`): preprocess 518x518 bilinear, FPN over layers 6/9/12, deformable attention decoder, 64 queries + scene. This is the richer perception path but is NOT what R3c trains on; R3c trains on the 8x8 tile features.

## 2. Exact spatial feature resolution

| Stage | Resolution | Tokens | Dim |
|---|---|---|---|
| Input | 518x518 | — | 3 |
| DINOv2 patches | 37x37 | 1369 | 768 |
| R3c tile features | 8x8 | 64 | 768 |
| Detector head memory | 8x8 | 64 | 128 (after token_proj) |

Information lost: 1369 -> 64 tokens (21x reduction). Fine spatial detail within each 4-5 patch tile is averaged; sub-tile object boundaries are blurred. The 8x8 grid is fixed and image-independent, so small objects and off-grid structure are under-resolved. This is the largest representational limitation R4 targets.

## 3. DINOv2 feature extraction and pooling

- Backbone: DINOv2 ViT-B/14, frozen, verified SHA-256 `0b8b82f8...8c73`.
- 12 transformer blocks, embed dim 768, patch size 14, no CLS in patch grid.
- R3c uses only layer-12 patch tokens (single layer), pooled to 8x8.
- Wave 3 FPN uses layers 6/9/12 -> 14/28/56 feature maps (via 2x/4x upsampling of 37x37). This is only used by the (separate) perception encoder, not by R3c.

## 4. How the 64 learned queries interrogate spatial features

`QueryDetectorHead` (`rhan_atlas/training/detector.py`):
- 64 learned queries (128-dim) + 2-layer cross-attention.
- Each layer: self-attention over 64 queries, cross-attention to 64 tile tokens (projected 768->128), FFN.
- Outputs: objectness logit + 4-dim box (sigmoid) per query.
- Loss `l_det`: Hungarian matching (cost = L1 - 2*prob, or + (1-IoU) in r3_iou mode); focal objectness; L1 + GIoU box losses.
- R3c uses `cost_mode="r2"`, `objectness_target="iou_soft"` (IoU-soft objectness targets).

## 5. How observations enter the RHAN belief architecture

- R3c produces 64 candidates/frame (box + objectness). These are detection measurements, not belief updates.
- `rhan_atlas` has typed heads, ontology, probabilistic inference, belief, observation, memory modules (see `rhan_atlas/`), but the R3c detector head is NOT wired into them; the G5 evaluation consumes candidate lists directly.
- Conclusion: existing memory/VOI components are largely specified, not implemented in the detection path. R4 must integrate the canvas as evidence into the query/belief layer, not as a detached detector.

## 6. DINOv2 ViT-B/14 geometry and positional encoding compatibility

- Patch size 14; 518/14 = 37 (exact, no remainder).
- Positional encoding in DINOv2 is learned absolute (1D) over 1369+1 tokens, fixed to the 37x37 grid.
- Implications for R4:
  - A foveated crop resized to 224x224 -> 16x16 = 256 patches: DINOv2's learned PE is for 37x37 positions, so cropped/resized inputs reuse the same 16x16 prefix positions, which is acceptable for feature extraction but loses the original spatial coordinate.
  - R4 must add its own spatial coordinate encoding (canvas-coordinate PE / RoPE-like) to bind glimpse tokens to canvas positions; DINOv2's internal PE cannot carry canvas coordinates.
  - SR-RoPE from CanViT is designed for DINOv3/16; for DINOv2/14, R4 must derive equivalent scene-relative rotations with base wavelength scaled to the 14-stride grid (e.g., 37 positions per axis at full resolution).
  - Multi-scale zoom: a 2x zoom crop covers 259x259 source pixels = ~18.5 patches; resizing to 224 changes the effective scale. Token-scale metadata must be stored explicitly (as the directive requires) so the canvas knows each token's source resolution.

## 7. Largest representational limitations (ranked)

1. Fixed 8x8 tile pooling discards sub-tile detail and is image-independent in layout.
2. Single layer (12) only; no multi-scale FPN in the detector path.
3. No spatial memory across glimpses/frames; each frame processed independently.
4. No active acquisition; R3c cannot request more detail where uncertain.
5. Object queries (64) attend to a coarse 8x8 memory; fine evidence cannot be recovered after pooling.

## 8. Existing memory/VOI components

- `rhan_atlas/perception`, `belief`, `observation`, `evidence`, `inference`, `memory` (check `rhan_atlas/`): present as modules; audit shows they are not on the R3c detection path. Treat as specified, not implemented, for R4 planning.