# MULMON_M3A_SIGNAL_AUDIT

## Source references

- Model: `MulMON_REPRODUCTION/models/mulmon.py` (`MulMON`, `_iterative_inference`, `sample_qz_uncertainty`).
- Modules: `MulMON_REPRODUCTION/models/modules.py` (`to_sigma`, `Gaussian_ll`, `kl_exponential`).
- Signal experiment: `MulMON_REPRODUCTION/scripts/run_m3a_signal_audit.py` (200 scenes, 5 conditions).
- Results: `MulMON_M3A_QUALITY_RESULTS.json`, `MulMON_M3A_UNCERTAINTY_RESULTS.json`.

## Candidate signals and mathematical interpretation

1. Gaussian slot posterior variance: `lmbda` stores `[mu_z, logvar_z]`; std = `exp(0.5*logvar)` (modules.to_sigma). Variance is `exp(logvar)`. Measured as mean over slots/dims before processing an observation. This is a model-internal posterior spread, not a calibrated epistemic uncertainty.
2. Reconstruction NLL / neg-ELBO: `_iterative_inference` returns `balancing_discount*total_loss`, where `loss = nll + kl_qz.mean()*weight`, with `nll = -sum Gaussian log-likelihood`. Captured as `nelbo`.
3. Per-observation reconstruction residual: MSE between `sum(masks*mu_x)` and input image.
4. Per-slot reconstruction contribution: variance of slot-wise `||mask_k * mu_x_k||` across slots.
5. Segmentation entropy: `-sum_k p_k log p_k` over slot masks, averaged over pixels.
6. Predictive variance across latent samples: `sample_qz_uncertainty` exists (MC sampling of latent z and decoding) but was not run in M3-A; posterior variance used as proxy. Status recorded in JSON.
7. Input quality: brightness (mean), contrast (std), blur (Laplacian variance), occlusion (zeroed region).
8. Mask quality: not computed as an input signal; segmentation mIoU vs synthetic GT is a downstream metric.

## Controlled corruption results (200 scenes, distinct 5 views)

| Condition | Query RMSE mean | Obs residual mean | Posterior var mean | Seg entropy mean | Laplacian var mean |
|---|---:|---:|---:|---:|---:|
| clean | 0.0461 | 0.00066 | 0.1703 | 0.02870 | 0.01972 |
| gaussian_noise | 0.2662 | 0.02336 | 0.1748 | 0.05820 | 0.16692 |
| blur | 0.0846 | 0.00233 | 0.1731 | 0.03060 | 0.00369 |
| brightness_contrast | 0.5005 | 0.08239 | 0.2196 | 0.02454 | 0.04559 |
| occlusion | 0.3788 | 0.02213 | 0.1684 | 0.14577 | 0.03455 |

## Signal validity

Pearson correlation with held-out query RMSE across all scene-condition samples:
- reconstruction NLL: 0.891
- observation residual: 0.884
- input contrast: 0.605
- posterior variance: 0.536
- input brightness: 0.501
- segmentation entropy: 0.310
- input Laplacian variance: 0.250

AUROC for corrupted vs clean (higher score = corrupted):
- observation residual: 1.00 for all four corruptions.
- NLL: (see JSON; high).
- posterior variance: moderate.
- input blur metric: detects blur (low Laplacian variance) but AUROC may be <0.5 for raw score; use direction-aware thresholding.

## Interpretation

- Reconstruction-based signals (NLL, per-observation residual) are the strongest predictors of downstream query degradation and perfectly separate the tested corruptions from clean in this synthetic setting.
- Posterior variance changes only modestly under corruption and is not a reliable standalone quality indicator.
- Segmentation entropy rises mainly under occlusion and segmentation degradation, not under photometric corruption.
- Input quality metrics distinguish damage types (blur metric for blur) but do not by themselves predict model failure; a novel clean viewpoint can have high reconstruction error without being a bad observation.
- No single scalar confidence score was formed; signals are reported separately.
