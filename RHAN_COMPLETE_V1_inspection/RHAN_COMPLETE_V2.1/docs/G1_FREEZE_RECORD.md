# G1 freeze record (2026-12-30): NOT FROZEN

The owner approved the proposal in `G1_THRESHOLD_SPEC.md` on 2026-12-23. This record fixes what was
approved and lists what section 6 of the spec still requires. `default_gate_specs()["G1"]` keeps
`threshold = None`, so G1 remains BLOCKED.

## Approved
| Item | Value |
|---|---|
| Criterion | `stage0a_feature_parity_abs_diff <= 1e-4` |
| Vectors | L2-normalised float32, per component, maximum absolute difference |
| Derivation id to use | `preregistered:g1_spec_v1` (a priori, float32 arithmetic) |
| Encoder | timm `vit_base_patch14_dinov2.lvd142m` @ `4685c99dabffe5affac90bd99dbffd25801ae58d` |
| Weights SHA-256 (local file) | `55cbb5d887b336d430e649c277b85a1429e724871f9d02ac16203235886d8c7b` |

## Update 2027-01-01: measured, still NOT FROZEN
`scripts/g1_parity.py`, results and image hashes in `g1_parity_20270101.json` (seed 7, 64 CO3D images,
8 categories, 16 sequences, RTX 4060).

| Measurement (max absolute difference, L2-normalised CLS) | Value |
|---|---|
| RHAN vs Stage 0A pipeline, CPU | 1.07e-6 |
| RHAN vs Stage 0A pipeline, GPU | 0 |
| Repeat extraction, CPU and GPU | 0 |
| GPU float32 vs CPU reference (spec section 5, reported separately) | 6.8e-4 |

- Weights: the file hash `55cbb5d8...` and Stage 0A's `375b4c89...` are the same checkpoint. The second
  is a hash of the loaded state dict; reproduced here.
- The first measurement failed (2.2e-2). Cause: `resize_crop` rounded the resize and crop differently
  from torchvision. Fixed, with a pixel-exact test; its preprocessing id changed, so older
  `resize_crop` caches are not reusable. The default `resize_squash` mode is unchanged.
- GPU and CPU features differ by more than 1e-4, so a cache is not portable between devices.
- Spec section 3 says a 14 x 14 patch grid. At 224 px with 14 px patches it is 16 x 16.
- Not covered: AMP/fp16 parity, and a sequence-clustered interval for GPU vs CPU.

## Still needed to freeze
The owner's `min_clusters` (the spec allows a stated value of at least 2 instead of a power analysis).
