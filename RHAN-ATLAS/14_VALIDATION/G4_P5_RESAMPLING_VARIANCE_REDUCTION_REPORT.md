# G4 P5: Low-Variance Unbiased Resampling Experiment

## Summary

P5 tests whether replacing 512 independent multinomial draws from the exact P3 option posterior with low-variance unbiased resampling schemes reduces estimator variance at fixed \(N=512\).

Implemented and tested arms:

- A0: multinomial baseline.
- A1: stratified resampling over option orderings (mass descending, mass ascending, birth count).
- A2: systematic resampling over mass-descending order.
- Residual resampling.

Not yet implemented: pivotal/SSP sampling and a separate exact Fearnhead--Clifford implementation. Residual resampling is used as the practical low-variance comparator.

## Results

Across 4 cases and 300 seeds per case:

- Multinomial assignment KL was high-variance, e.g. case 11 mean 0.1229, std 0.0647, p95 0.2418.
- Stratified resampling reduced this to roughly mean 0.049, std 0.015, p95 0.077.
- Systematic resampling was best or tied: case 11 mean 0.0436, std 0.0124, p95 0.0667.
- Per-detection KL p95 fell from 0.0626--0.1071 under multinomial to 0.0005--0.0601 under stratified/systematic, with systematic at 0.0005--0.0007 in three of four cases.

## Unbiasedness check

A 500-seed bias check on case 11 found maximum absolute assignment-probability bias below \(10^{-4}\) for stratified, systematic, and residual sampling, versus about \(1.2 \times 10^{-3}\) for multinomial. This supports the conclusion that the variance reduction is not coming from bias.

## Interpretation

The result is promising and addresses the finite-sample variance problem directly. It does not change the target distribution, does not force tail histories into the particle set, and does not rely on RJMCMC. However, it remains an isolated experimental result on small enumerated cases. It has not been integrated into the production filter, run under official G4 conditions, or scaled beyond two-epoch enumeration.

## Classification

RJMCMC remains `RJMCMC_CORRECT_BUT_NO_MEASURED_ADVANTAGE`.

P5 status: `P5_PROMISING_UNBIASED_VARIANCE_REDUCTION`.

G4 remains FAIL. No production code, thresholds, particle budget, or frozen artifacts were changed.
