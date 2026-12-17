# RHAN_R4_ARCHITECTURE_SPEC

**Date:** 2026-12-01
**Status:** Isolated development research track. R3c frozen baseline preserved.

## 0. Constraints (unchanged)

- ADR-016 prior-only, S-02/S-09, alpha, +0.10 margin unchanged.
- R3c checkpoint hash `e9fb5430...` untouched.
- No holdout access, no H-7/H-8, no confirmatory G5, no Git commits.
- New independent pilot reserved; not touched until candidate frozen.

## 1. Component A — Foveated Evidence Encoder

- Teacher: frozen DINOv2 ViT-B/14 (verified hash).
- Input: full frame 518x518 (teacher). Glimpses: crop at fixation (fx,fy) with zoom z, resize to 224x224, DINOv2 forward -> 16x16 = 256 patch tokens (768-dim).
- Peripheral context: at least one glimpse at zoom 1 covering the whole frame (low detail) OR a downsampled 112x112 (8x8 patches) coarse glimpse. Prototype used whole-frame-resized peripheral.
- Multi-fixation: N glimpses per frame, configurable.
- Configurable zoom: {1,2,4} (extensible).
- Preserve exact spatial coordinates and token-scale metadata: each glimpse token carries (canvas_x, canvas_y, scale) alongside features.
- Training: uniformly random glimpse positions/zooms/counts (policy generalization), as in the paper.

## 2. Component B — Persistent Spatial Canvas

- Canvas: HxW spatial grid of D-dim tokens (prototype: 8x8, D=128; production target: 16x16 or 32x32, D=256 to match R3c).
- Sequence per glimpse:
  1. Read: glimpse tokens (queries) cross-attend to canvas (keys/values).
  2. Process: self-attention over glimpse tokens.
  3. Write: canvas (queries) cross-attend to glimpse tokens (keys/values), residual add.
  4. Normalize: RMSNorm on canvas tokens.
- Positional encoding: canvas-coordinate PE for canvas slots; glimpse tokens get PE from their mapped canvas coordinates + scale. RoPE/SR-RoPE equivalent to be derived for DINOv2/14 (see audit).
- Canvas initialised from a single learned patch broadcast to target resolution (inference-time resolution flexibility, per CanViT).
- No canvas-side self-attention or MLP (efficiency), per paper: canvas evolves only via read/write cross-attention.

## 3. Component C — Active Observation Policy (RHAN-owned)

Inputs (no ground-truth locations at eval):
- Current object hypotheses (64 queries).
- Prediction uncertainty (box log-variance).
- Query disagreement (variance across queries / MC).
- Missing spatial evidence (canvas coverage / entropy).
- Contradictory observations (belief inconsistency).
- Expected information gain.
- Estimated observation cost.

Output: next fixation (fx,fy) and zoom. Compare uniform-random vs uncertainty/VOI-guided. Stopping rule: adaptive computation (halt when expected gain < cost).

## 4. Component D — RHAN Belief Integration

- Canvas supplies evidence to the existing object-query and belief-update architecture.
- Query-to-canvas attention: R3c's 64 queries cross-attend to canvas (replacing or augmenting 8x8 tile cross-attention).
- Object-centric evidence accumulation: canvas tokens are spatial; queries aggregate per-object.
- Reliability/provenance: each canvas write tagged with source glimpse id, timestamp, scale, confidence; stale detection for moving objects (CO3D).
- Belief revision after new glimpses: canvas updates are residual; queries re-decode.
- Contradiction preservation: do not overwrite; accumulate with provenance (no silent averaging).
- Adaptive computation/stopping: integrate with AIS halting where applicable.

## 5. Multi-view memory alignment (CO3D)

- Do not carry a 2D image-space canvas blindly across viewpoints.
- Audit camera geometry: CO3D provides camera intrinsics/extrinsics per frame; verify availability in development manifests (see data audit).
- Options: camera-motion compensation (warp canvas by relative pose), view-aware feature alignment, object-centric memory, canonical object-coordinate memory where feasible, reliability gating for stale observations.
- Memory lag mitigation: timestamp + pose gating; decay stale canvas regions; contradiction flags.

## 6. Interfaces preserved

- 64-query detection interface preserved initially (R3c compatibility).
- Comparators: ADR-016 prior-only + frozen DINOv2 prototype unchanged.
- Evaluation: Option B compound criterion (LCB95 Delta1>0.10 AND Delta2>0.10).

## 7. Ablation plan

1. R3c baseline (frozen).
2. Foveated encoder, no persistent memory.
3. Foveated + persistent canvas.
4. Canvas + VOI-guided glimpse selection.
Plus: positional encoding (none / canvas-PE / RoPE), RMS rescaling (on/off), read/write (on/off). One change at a time.