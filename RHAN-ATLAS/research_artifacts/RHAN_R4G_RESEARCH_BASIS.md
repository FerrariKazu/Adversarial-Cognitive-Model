# RHAN-ATLAS R4g — Research Basis and Adaptation Record

This file records what was taken from each reference, what was reproduced, what
was adapted, and what remains unverified. It is written **before** results.

## A. Primary: LeJEPA-style mask-supervised object-centric learning
Geusen & Konukoglu, ETH Zürich, arXiv:2607.02404v2 (Oct 2026).

| paper element | R4g implementation | status |
|---|---|---|
| patch feature projection | `ObjectAggregator.proj` (768→512→256, GELU) | implemented, tested |
| mask-weighted mean object query | exact weighted mean over visible patches | implemented, tested |
| mask-restricted cross-attention | one object query attends only to visible patches via `key_padding_mask`; background patches have zero influence (tested) | implemented, tested |
| residual + residual MLP | query residual, then `h + MLP(h)`, LayerNorm, L2 | implemented |
| object-level alignment across views | predictor + stop-gradient smooth-L1, symmetric over two views | implemented, tested |
| SIGReg anti-collapse | sketched isotropic-Gaussian Epps–Pouley statistic on random projections, Gaussian weighting `e^{-t²/2}dt`; verified to reject collapsed/non-Gaussian samples and to backpropagate | implemented, tested |
| separate instance-binding space | `PatchHead` 768→128 + cross-view InfoNCE over object patch descriptors, plus background separation margin | implemented, tested |
| copy-paste augmentation | image-space donor paste with exact masks, non-overlapping placement, host/donor instance ids, same- and different-category donors | implemented, tested |
| jointly trained ViT | **not reproduced**: backbone frozen, features cached; only light heads trained | documented adaptation |

Consequence: R4g is a *frozen-backbone adaptation* of the method, not an exact
reproduction. Any advantage is attributable to the object-centric head and
objectives on DINOv2 features, not to representation learning in the ViT.

## B. Shared vs unique information — FactorCL (Liang et al., NeurIPS 2023, arXiv:2306.05268v2)

Scheduled for Phase 2 only if Phase 1 shows a retrieval advantage. The planned
adaptation is `Z_shared` / `Z_private` with diagnostics that the private branch
retains retrievable detail (local-part probe). It is **not** FactorCL: no
arbitrary mutual-information estimator is claimed, and the original multiview
assumptions are not imported wholesale.

## C. CAFE — correlation-aware evidential fusion (Wang et al., arXiv:2611.33900v1)

Scheduled for Phase 3 only if Phase 1 succeeds. The intended contribution is
redundancy discounting between views, keeping provenance records for every
source. Low cosine similarity is **not** treated as contradiction; redundancy,
complementarity and contradiction remain separate.

## D. MulMON (Li, Eastwood & Fisher, arXiv:2111.07117v1)

Adapted as the principle that extra observations must improve the internal
representation rather than overwrite it: R4g evaluates a single-view condition
against the multi-view condition on identical frames, and tests held-out part
queries against global galleries. No 3-D object slot architecture is introduced.

## E. Geometric aggregation (Tulsiani et al., arXiv:2007.10300v2)

Used as the conceptual reference for accumulating evidence in a shared frame.
R4g's fusion is in **image-plane feature space**, not verified 3-D
correspondence; no claim of cross-camera geometry is made.

## F. Supporting references

- Koromilas et al., arXiv:2507.06979v1 — multi-view contrastive framing of the
  alignment objective (we use a JEPA predictor rather than full InfoNCE at the
  object level).
- InfoGeo, arXiv:2605.07099v5 — object-centric cross-view generalization; used
  as motivation for instance-level retrieval, not implemented.
- Dual Cross-Attention, arXiv:2205.02151v1 — attention restricted to object
  evidence; echoed by the mask-restricted attention.
- Layer-Specific Prompt Fusion, arXiv:2606.26379v1 — not used (no prompt tuning).
- Trusted Multi-View Classification, arXiv:2204.11423v3 — evidential uncertainty;
  only a confidence/reliability diagnostic is produced, not an evidential head.

## Explicit non-claims

- Not an exact LeJEPA reproduction (frozen backbone, different data/protocol).
- Not FactorCL and not CAFE unless those objectives are actually implemented.
- Not multi-instance CO3D: masks are per-sequence single-object foreground masks.
- No claim of 3-D correspondence or camera geometry.
- No claim that reconstruction MSE implies object understanding.
