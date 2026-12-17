# RHAN_M4B_FACTORCL_TRANSFER_ANALYSIS

## Original FactorCL assumptions

FactorCL (Liang et al., NeurIPS 2023, arXiv:2306.05268) addresses multimodal representation learning under the assumption of multi-view redundancy: shared information between modalities is necessary and sufficient for downstream tasks. It formalizes:

- Two modalities `X1`, `X2` and task `Y`.
- Shared, unique, task-relevant, and task-irrelevant information.
- Factorization of task-relevant information into shared and unique components.
- Estimation of mutual information using tractable bounds (InfoNCE lower bound, CLUB upper bound).

Its goal is to retain modality-unique task-relevant information that multi-view contrastive learning discards.

## Applicability to MulMON successive visual views

MulMON processes successive visual views of the same scene. These are not independent modalities in the FactorCL sense; they are repeated observations of the same underlying scene with viewpoint-dependent visibility and rendering.

- Shared component: scene geometry, object identities, and layout.
- View-specific component: camera pose, visibility, occlusion, and per-view rendering.
- Both components can be task-relevant for held-out viewpoint prediction.

Thus, successive views partially satisfy FactorCL's multi-view redundancy assumption, but the assumption that shared information is sufficient is not appropriate: view-specific information is often necessary for predicting novel viewpoints.

## What a faithful adaptation would require

- Explicit shared/view-specific latent factors, not arbitrary projections.
- A derivation showing how task relevance is decomposed across views.
- Mutual-information estimation or validated bounds over view representations.
- Evidence that view-specific factors improve held-out prediction.

## M4-B assessment

MulMON's view-conditioned decoder separates view-specific rendering from slot content, but no shared/view-specific decomposition is learned or measured. M4-B does not implement FactorCL. Arbitrary shared/private projections would not constitute a FactorCL reproduction.

## Conclusion

FactorCL is a candidate future mechanism, but only after a defensible derivation for visual views and a validated shared/unique decomposition. It is not supported by M4-B evidence.
