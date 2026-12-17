# MULMON_M3C_TRANSFER_ANALYSIS

## M3-B vs M3-C comparison

### Quality signals (AUROC corrupted vs clean)

| Signal | M3-B (CLEVR-MV, 50 scenes) | M3-C dev (50 scenes) | M3-C final (450 scenes) |
|---|---|---|---|
| Reconstruction residual | 0.979 | 0.946 | 0.922 |
| NELBO | 0.973 | 0.954 | 0.933 |
| Posterior variance | 0.586 | 0.583 | 0.613 |
| Segmentation entropy | 0.605* | 0.638 | 0.57? |
| Brightness | 0.501* | 0.479 | - |
| Contrast | - | 0.823 | - |
| Laplacian (blur) | 0.250* | 0.727 | - |

(*M3-A values)

### FPR on clean novel viewpoints

| Signal | M3-B | M3-C final |
|---|---|---|
| Residual | 0.060 | 0.027 |
| NELBO | 0.080 | 0.053 |
| Posterior variance | 0.060 | 0.051 |

### Novelty / held-out contribution (marginal RMSE improvement)

| Condition | M3-B | M3-C dev | M3-C final |
|---|---|---|---|
| Familiar clean | 0.0033 | 0.0039 | 0.0045 |
| Novel clean | 0.0075 | 0.0075 | 0.0097 |
| Near-duplicate | 0.0062 | 0.0073 | 0.0078 |
| Repeated | 0.0033 | 0.0039 | 0.0045 |

### Recurrent computation (slot analysis)

| Metric | M3-B | M3-C |
|---|---|---|
| First-step state change | 44.09 | 46.87 |
| Second-step state change | 13.07 | 14.22 |
| Ratio | 3.37 | 3.30 |

## Conclusions

- Reconstruction residual and NELBO transfer strongly: AUROC 0.92-0.95 on CLEVR-Aug (vs 0.98 on CLEVR-MV). Still high, with low FPR on clean novel viewpoints.
- Posterior variance remains moderate (~0.58-0.61), consistent with M3-B.
- Novel viewpoints yield larger held-out RMSE improvement than familiar/repeated views, replicating the novelty finding. Repeated views match familiar (repeated refinement not interchangeable with new information).
- Slot analysis replicates the large first-step vs subsequent-step state change ratio (~3.3), indicating recurrent computation benefit persists.
- Clean novel viewpoints remain distinguishable from corrupted observations (FPR 0.03-0.05 for residual/NELBO), though absolute AUROC is slightly lower than M3-B, likely due to the more complex shape distribution and higher object counts.

## Limitations

- Released dataset differs from paper's CLE-Aug (3000/628 vs 2434/500 scenes); checkpoint trained on paper version. Transfer evidence, not exact replication.
- 128 scenes of test set unused; 500 of 628 reserved.
- No natural-image generalization claim.