# MULMON_SOURCE_AUDIT

## Source

- Repository: https://github.com/NanboLi/MulMON
- Revision: `2175dcf5ec908d7ff4822b24eea3af1d70e7776a`
- License: see repository `LICENSE`.

## Architecture

MulMON is an object-centric multi-view scene model. Core components:

- `SpatialBroadcastDec`: spatial broadcast decoder producing RGB and alpha/mask logits per slot.
- `RefineNetLSTM`: refinement network that updates slot latents using image-space gradients and likelihoods.
- `view_encoder`: maps viewpoint coordinates to viewpoint codes.
- `projector`: projects sampled 3D slot latents plus viewpoint code into decoder latent space.
- Latent distribution parameters `lmbda` per object slot, initialized from `lmbda0`.

## Recurrent update mechanism

- Slot latents are initialized from a learned `lmbda0`.
- For each observation view, `_iterative_inference` performs 5 inner iterations.
- Each iteration samples slot latents, decodes RGB/masks, computes reconstruction NLL and KL divergence, then refines `lmbda` with `RefineNetLSTM`.
- The refined `lmbda` carries state into the next observation.
- Query views are rendered from the accumulated slot state using the query viewpoint code.

## Object correspondence

- Fixed number of slots (`K=7`).
- No explicit learned correspondence module; slot persistence is maintained through recurrent refinement and permutation-invariant mixture likelihood.
- Slot identities are not supervised as physical-object identities; evaluation uses Hungarian-style IoU matching.

## Data

- Supplied `clevr_mv`: 1500 train scenes and 1500 test scenes, 10 views each, 64x64 images.
- Masks are generated/synthetic CLEVR masks, not LangSAM/XMem masks.
- Viewpoints are CLEVR camera locations normalized in `normalise_viewpoints`.

## Pretrained checkpoints

- `mv_MulMON_log/saved_models/checkpoint-epoch2000.pth`
- `aug_MulMON_log/saved_models/checkpoint-epoch2000.pth`
- `jaco_MulMON_log/saved_models/checkpoint-epoch3000.pth`

## Implementation/paper differences noted

- The code comment states that viewpoint conditioning is removed from the information-gain term relative to the paper.
- Some pretrained checkpoints are described by authors as slightly under-trained.
- Published `clevr_aug` differs slightly from the paper's CLE-Aug.