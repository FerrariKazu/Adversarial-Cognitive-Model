# MULMON_M3B_SIGNAL_VALIDATION

## Design

Quality and novelty are separated by factorial condition. Signals are evaluated across 50 scenes x 10 condition/corruption combinations (500 samples), with clean familiar/novel as negatives and corrupted familiar/novel as positives.

## Quality signals

| Signal | Corr with query RMSE | AUROC (corrupted vs clean) | FPR on clean novel | FNR on corrupted familiar |
|---|---:|---:|---:|---:|
| Reconstruction residual | 0.436 | 0.979 | 0.06 | 0.00 |
| NELBO | 0.446 | 0.973 | 0.08 | 0.075 |
| Posterior variance | -0.035 | 0.586 | 0.06 | 0.79 |
| Segmentation entropy | 0.572 | 0.677 | 0.06 | 0.62 |
| Contrast | 0.540 | 0.835 | 0.00 | 0.275 |
| Laplacian variance | -0.057 | 0.743 | 0.00 | 0.25 |
| Brightness | -0.012 | 0.475 | 0.00 | 0.73 |
| Slot contribution variance | -0.232 | 0.491 | 0.02 | 0.745 |
| State change | 0.355 | 0.534 | 0.14 | 0.88 |

## Findings

- Reconstruction residual and NELBO are the strongest quality detectors (AUROC ~0.97-0.98) and rarely flag clean novel views (FPR 0.06-0.08).
- Posterior variance is not a reliable standalone quality indicator (AUROC 0.586, FNR 0.79).
- Input quality metrics are condition-specific: contrast and Laplacian variance detect some corruptions but have high false-negative rates for familiar corrupted views.
- Segmentation entropy is useful mainly for occlusion (high in occlusion conditions).
- Novelty measures (camera separation, image MSE, patch difference) are not quality detectors: AUROC ~0.5-0.6 and FNR ~1.0, as expected; they measure viewpoint difference, not damage.

## Conclusion

Quality detection is partially separated from novelty. Reconstruction-based signals identify damaged evidence without heavily flagging legitimate novel viewpoints. Posterior variance and most input metrics remain weak. Signals are reported separately; no scalar confidence score is formed.
