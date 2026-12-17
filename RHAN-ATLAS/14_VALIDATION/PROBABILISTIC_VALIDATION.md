# Probabilistic Validation

**Status:** NORMATIVE / VALIDATION TARGET · **Version:** 1.0

| ID | Property | Metric | Setup | Threshold (proposed) |
|---|---|---|---|---|
| V-01 | Posterior accuracy | KL to exact oracle | 1000 synthetic small problems | median KL < 0.01 |
| V-02 | Assignment calibration | reliability curve | synthetic known assignments | ECE < 0.05 |
| V-03 | Likelihood-ratio calibration | reliability of ℓ | synthetic factors | slope 0.9–1.1, intercept ±0.1 |
| V-04 | Dependence sensitivity | posterior shift vs ρ | synthetic shared latent | monotone; band covers truth |
| V-05 | Uncertainty calibration | PIT / coverage | synthetic Gaussian | 95% interval covers 93–97% |
| V-06 | Predictive coverage | interval coverage | held-out sequences | 90% nominal → 85–95% |
| V-07 | Residual mass | empirical omitted mass | enumerate all small cases | ≤ computed bound |
| V-08 | Particle consistency | ESS vs error | N sweep | error decreases with N; no false guarantee |
| V-09 | Rejuvenation | acceptance / diversity | synthetic multimodal | diversity > 5%; acceptance logged |
| V-10 | UKF consistency | NEES | linear-Gaussian | within chi-square 95% |

## Interpretation

- A failed calibration test blocks the associated decision use; it does not block
  the structural duplicate/neutral guarantees.
- A bound is reported with its scope; no bound is presented as a model-validity
  claim.
- Thresholds are proposed and must be justified on the selected domain before
  release.
