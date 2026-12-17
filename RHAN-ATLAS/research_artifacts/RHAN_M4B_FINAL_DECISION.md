# RHAN_M4B_FINAL_DECISION

## Decision: PARTIAL_REDUNDANCY_COMPLEMENTARITY_EVIDENCE

## Report

- Current M4-A measurements partially predict marginal task benefit. The strongest associations with held-out RMSE improvement were latent-state displacement (r=0.493), segmentation entropy (r=0.484), contrast (r=0.471), mask difference (r=0.460), and NELBO (r=0.411). Reconstruction residual (r=0.246) and camera separation (r=0.142) were weaker.
- Redundant and complementary observations can be distinguished operationally: exact duplicates improved RMSE by 0.00270, while near-duplicate and novel views improved by 0.00558 and 0.00498 respectively.
- Pairwise interactions are measurable and consistently negative, indicating subadditive overlap. Triple interaction was also negative.
- Computational refinement is not fully controlled. Repeated observation provides a small benefit (0.00270), and MulMON has no native no-image refinement path; repeated observation remains an upper bound, not a pure control.
- FactorCL and CAFE are not defensible next mechanisms without further derivation: FactorCL requires shared/view-specific factorization; CAFE requires an evidential representation and correlation-aware fusion. Neither is implemented.
- Semantic complementarity remains unproven because cross-view object correspondence is resolved only at evaluation time.
- All observations remain retained. No admission, rejection, training, or architecture changes were made.

## Limitations

- 20 exposed CLEVR-Aug scenes; no independent validation claim.
- No natural-image generalization.
- Small sample for descriptor validation (60 observations).
- No multi-seed RNG sensitivity study beyond fixed seeds.

## Authorization

This result authorizes a deterministic semantic evidence-reasoning prototype only. It does not authorize neural training, automatic evidence admission, or canonical architecture changes.
