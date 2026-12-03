# Visual Encoder

**Status:** NORMATIVE (specified) / implemented — Wave 3, contract-verified on
synthetic inputs only; G5 `NOT RUN` (see `14_VALIDATION/ACCEPTANCE_MATRIX.md`
v1.5, `14_VALIDATION/WAVE_03_G5_V2_EVALUATION.md`) · **Version:** 1.1

## Backbone

ViT-B/14-class frozen or lightly adapted trunk. Backbone width 768 is internal;
object representation width is 256. Feature widths may differ by head.

## Multi-scale processing

1. Patch tokens from layers `{6, 9, 12}` are reshaped to grids at strides
   `{14, 14, 14}` with resolutions `H/14 × W/14`.
2. A lightweight FPN (1×1 lateral + 3×3 smoothing, bilinear upsampling) produces
   three levels at strides 14, 28, 56.
3. A deformable attention decoder with `N_q = 64` object queries attends to all
   levels and the scene token.

## Heads

| Head | Output | Semantics |
|---|---|---|
| Objectness | logit per query | detection confidence, not existence |
| Box | `(c_x,c_y,w,h)` + log-scale | image-plane Gaussian parameters |
| Mask | `H/4 × W/4` logits per query | soft segmentation |
| Category | `C+1` logits | task category + unknown/other |
| Color family | `K_c` logits | coarse visual family |
| Visibility | 4 logits | visible / partial / occluded / outside FOV |
| Geometry uncertainty | log variances | heteroscedastic measurement noise |
| Object token | 256-D | entity representation for association/factors |
| Scene token | 256-D | global context, not an entity |

## Training targets

Boxes/masks from CO3D object annotations where valid; category from sequence
category; visibility from mask/occlusion construction; geometry variance from
held-out residuals. No target is fabricated where annotations are absent.

## Inference contract

`encode(image_batch) -> VisualMeasurements {detections[], scene_token,
preprocess_version, encoder_version}`. The encoder never emits a posterior and
never applies duplicate canonicalisation.
