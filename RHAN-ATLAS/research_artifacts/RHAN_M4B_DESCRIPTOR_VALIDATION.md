# RHAN_M4B_DESCRIPTOR_VALIDATION

## Method

M4-A descriptors were correlated with offline marginal held-out query RMSE improvement across 60 candidate observations (3 candidate types x 20 scenes). Pearson correlations are exploratory and unadjusted. No threshold was selected.

## Result

| Descriptor | Pearson r with marginal RMSE improvement |
|---|---:|
| Computation: latent-state displacement | 0.493 |
| Quality: segmentation entropy | 0.484 |
| Quality: contrast | 0.471 |
| Novelty: mask diff | 0.460 |
| Quality: brightness | -0.459 |
| Quality: NELBO | 0.411 |
| Novelty: image MSE | 0.343 |
| Novelty: patch diff | 0.319 |
| Quality: reconstruction residual | 0.246 |
| Novelty: mask IoU | -0.233 |
| Novelty: camera separation | 0.142 |
| Quality: blur | 0.057 |
| Computation: refinement iterations | undefined (constant) |

## Interpretation

- Current M4-A measurements have moderate, not strong, association with task benefit.
- The strongest single descriptors are latent-state displacement, segmentation entropy, contrast, mask difference, and NELBO.
- Reconstruction residual, the strongest M3 quality signal, is only weakly associated with marginal benefit in this M4-B sample (r=0.246).
- Camera separation is weakly associated with benefit (r=0.142), confirming that viewpoint diversity alone is not a reliable proxy for task value.
- Blur is effectively uninformative (r=0.057).
- Refinement iterations are constant in this protocol and cannot be evaluated.

## Descriptor combinations

No composite model is proposed. The moderate correlations and small sample (60 observations) do not support a validated online predictor. Any future composite must be calibrated on a held-out split and must not use offline benefit as an input.

## Conclusion

M4-A descriptors contain signal, but not enough to predict task-conditioned value reliably. They should remain advisory and non-admitting.
