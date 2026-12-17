# RHAN_M4B_INTERACTION_ANALYSIS

## Method

For candidates `x`, `y`, and state `S`:

- `marg(x) = RMSE(S) - RMSE(S+x)`
- `joint(x,y) = RMSE(S) - RMSE(S+x+y)`
- `interaction(x,y) = joint(x,y) - (marg(x) + marg(y))`

Negative values indicate subadditive overlap/redundancy; positive values indicate synergy.

## Result

| Pair | Interaction RMSE mean | 95% CI | Interaction mIoU mean | Order difference mean |
|---|---:|---|---:|---:|
| Familiar + Near | -0.00330 | [-0.00539, -0.00146] | -0.01288 | +0.00067 |
| Familiar + Novel | -0.00229 | [-0.00425, -0.00059] | -0.00791 | +0.00016 |
| Near + Novel | -0.00375 | [-0.00610, -0.00177] | negative (see JSON) | -0.00050 |
| All three | -0.00669 | [-0.01091, -0.00299] | not separately reported | not applicable |

Triple interaction is also negative.

## Interpretation

- Pairwise interactions are measurable and consistently negative.
- The benefit of adding a second observation is smaller than the sum of its individual benefit, indicating redundant overlap between views.
- The near+novel pair has the largest negative interaction, suggesting strong overlap in the information acquired by two separated but still related views.
- Order effects are small and their confidence intervals include zero; no reliable order dependence was found in this 20-scene sample.
- Interaction is not additive; evidence contributions must be evaluated jointly, not as independent scalars.

## Limitations

- 20 exposed scenes.
- Interactions are measured only for three candidate types.
- Negative interaction does not identify the source of overlap (geometry, object visibility, or recurrent-state saturation).
