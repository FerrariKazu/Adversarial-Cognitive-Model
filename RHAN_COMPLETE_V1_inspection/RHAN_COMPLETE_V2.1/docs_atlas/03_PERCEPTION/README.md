# 03 — Perception

## W0 Frozen encoder
DINOv2 ViT-B/14 (`timm/vit_base_patch14_dinov2.lvd142m`, pinned revision). Run once into a sharded,
hash-verified, resumable feature cache with per-row provenance. Datasets via adapters (CO3D, synthetic).
Splits by sequence.

## S1 Semantic head
A linear probe / semantic head on global features producing per-view logits (Stage-1B-style).

## W1 Object-centric representation
Mask head (predicted masks), pooling baselines (CLS, mask-pooled, ROI), Slot Attention
(DINOSAUR-style feature reconstruction), pose-aware object encoder (identity + view code),
Hungarian tracker, typed ObjectState. Comparison harness measures every arm on identical features.
Ground-truth masks are an ablation only and are refused in production (masks.py guard).

## Extension: Stage 1B adapter
`rhan/evidence/stage1b_compat.py` defines the project spec `stage1b-v1` with validators and
conformance fixtures. True external compatibility unverified.
