# MULMON_M3B_COMPUTATION_VS_INFORMATION

## Central experiment

Equal-budget comparison (prior [0,1] plus one candidate) across:

- Repeated observation (same view again).
- Familiar clean (exact duplicate).
- Near-duplicate clean view.
- Novel clean view.

## Results (50 scenes)

| Condition | Query RMSE | Marginal RMSE improvement |
|---|---:|---:|
| Baseline prior only | 0.05329 | - |
| Repeated observation | 0.05004 | +0.00325 |
| Familiar clean (duplicate) | 0.05004 | +0.00325 |
| Near-duplicate clean | 0.04713 | +0.00616 |
| Novel clean | 0.04583 | +0.00746 |

## Interpretation

- Additional computation/refinement alone (repeated observation) improves query RMSE by +0.00325.
- New information from a distinct viewpoint improves more: near-duplicate +0.00616, novel +0.00746.
- Thus information gain and computational benefit are operationally distinguishable: distinct views outperform repeated views.
- However, MulMON has no native refinement-only path without an image. Repeated observation remains an upper bound on refinement benefit, not a pure no-image control. A fully causal isolation was not achieved.

## Conclusion

Computation and information are distinguished operationally but not causally isolated. Repeated processing helps even without new visual information; new views help more.
