# RHAN_R4_AVIT_PAPER_MAPPING

**Date:** 2026-12-01
**Owner:** FerrariKazu
**Paper:** Active Vision Transformers, arXiv:2611.39952v1 (Fry, Kim et al.)
**Scope:** Isolated R4 development research track. No changes to frozen R3c.

## 1. Paper summary (as relevant to RHAN)

aViT adapts a pretrained task-agnostic vision foundation model (DINO) to be
compute-efficient via **foveated tokenisation**: a small number of
multi-resolution glimpses replace the full patch grid, and a **persistent
lightweight spatial memory (canvas)** accumulates dense scene features over
time and across frames. Training is label-free: reconstruct the teacher's dense
features from glimpses (passive-to-active dense latent distillation) with
randomised glimpse locations, zoom levels and lengths, so the policy
generalises. aViT reports up to 10x compute reduction vs a full ViT-B/L
encoder on 2D segmentation/depth, trained in ~22h on one GPU.

CanViT (arXiv:2603.22570, related) adds **scene-relative RoPE (SR-RoPE)**
binding a retinotopic backbone to a spatiotopic canvas, an asymmetric
cross-attention "Canvas Attention" (read/write), RMS memory rescaling, and
policy-agnostic passive-to-active distillation on DINOv3 with 13.2M scenes.

## 2. Concept-to-RHAN mapping

| Paper concept | RHAN R4 use | Status in RHAN today |
|---|---|---|
| Foveated tokenization | Replace the fixed 8x8 tile pooling of R3c with variable-resolution glimpse tokens that keep fine detail near fixations and coarse context in the periphery. | Not implemented. R3c uses fixed 8x8 tiles from a 37x37 DINOv2 grid. |
| Multi-resolution glimpses | Support configurable zoom (1x/2x/4x) and multiple fixations per frame; token count adapts to compute budget. | Not implemented. |
| Persistent spatial canvas | Teacher-aligned dense feature memory (8x8 or higher) that persists across glimpses and (for CO3D) across frames. | Not implemented. Memory/VOI components in `rhan_atlas` are specified but not wired into the detector. |
| Read cross-attention (glimpse <- canvas) | Glimpse tokens are contextualised by existing canvas memory before processing. | Not implemented. |
| Self-attention over glimpse tokens | Contextualises current evidence within a glimpse sequence. | Partial: `_CrossAttentionLayer` has self-attn over 64 queries, but not over glimpse tokens. |
| Write cross-attention (canvas <- glimpse) | Updated glimpse information modifies spatial memory. | Not implemented. |
| RoPE / SR-RoPE spatial encoding | Bind retinotopic glimpse tokens to spatiotopic canvas coordinates; required for variable zoom/position. | Not implemented. Need DINOv2/14-compatible variant (see audit). |
| RMS memory rescaling | Control feature magnitudes after repeated canvas updates (prevent drift/explosion). | Not implemented. LayerNorm is used in detector; RMSNorm absent. |
| Teacher-student distillation | Frozen DINOv2 ViT-B/14 is the teacher; R4 reconstructs teacher dense features from glimpses (label-free). | Partially: R3c trains on derived boxes, not feature reconstruction. |
| Random glimpse training / policy generalization | Train with uniformly random glimpse positions/zooms so the policy generalises; policy is learned/evaluated separately. | Not implemented. |
| Object-centric / multi-fixation strategies | RHAN's 64 object queries can drive or consume canvas evidence; multiple fixations target uncertain regions. | Partial: 64 queries exist; not connected to a canvas. |
| Memory persistence & temporal lag | Across-frame canvas for CO3D; detect and gate stale observations. | Not implemented. |
| Ablations | Foveated w/o memory, +canvas, +VOI policy, PE, rescaling, read/write. | Planned for R4. |

## 3. What RHAN should NOT take from the paper

- The paper's DINOv3/16 geometry and SR-RoPE constants do not transfer unchanged to
  DINOv2 ViT-B/14 (patch 14, 12 layers, 768-dim). R4 must derive its own positional
  encoding for 14-stride patches (see `RHAN_R4_CURRENT_PIPELINE_AUDIT.md`).
- The paper's canvas is a general dense feature memory; RHAN must keep it connected to
  the 64-query belief architecture (R3c interface), not let it become a standalone detector.
- The paper trains a full backbone adaptation; R4 starts frozen-backbone and evaluates
  LoRA before any full fine-tuning (resource-conscious).
- The paper's policy is not RHAN's VOI policy; RHAN's policy must use object hypotheses,
  uncertainty, query disagreement, missing evidence, contradiction, expected information
  gain and cost — not ground-truth locations at eval time.

## 4. R4 design implications

1. Keep R3c frozen as baseline; R4 is an isolated track with its own partitions.
2. First milestone: feature-reconstruction prototype (frozen DINOv2 teacher) — done,
   see `RHAN_R4_FEATURE_RECONSTRUCTION_RESULTS.json`.
3. Then connect canvas to R3c-compatible 64-query decoder and measure detection vs
   glimpse count (full-frame / static foveated / foveated+canvas / +VOI).
4. Multi-view (CO3D) alignment is a separate, required audit before any cross-frame
   canvas claim — see `RHAN_R4_DATA_AND_MEMORY_ALIGNMENT_AUDIT.md`.

## 5. Honest feasibility finding

The minimal prototype (8 epochs, 60 train frames, random glimpses, frozen DINOv2)
reconstructs 8x8 teacher tile features at cosine ~0.44-0.45 with MSE ~1.49-1.51,
with no meaningful gain from 1->2->4 glimpses. This indicates the read/write canvas
and positional encoding need further work (better PE, more training, more capacity,
or a stronger write) before claiming representational advantage. It does NOT
establish detector improvement; detection experiments are the next step.