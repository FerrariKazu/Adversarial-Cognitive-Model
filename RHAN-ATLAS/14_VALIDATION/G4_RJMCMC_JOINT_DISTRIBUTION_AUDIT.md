# G4 RJMCMC Joint-Distribution Audit

## Purpose

This audit tests the critique that an invariant RJMCMC kernel applied independently to exact P3 samples cannot systematically improve expected posterior metrics. It also checks whether the earlier P3R improvement came from the RJMCMC transition or from independent sampling variation.

## Key theoretical point

P3 samples \(X_i \sim \pi\) from the exact two-epoch posterior. If \(K\) is \(\pi\)-invariant and applied independently to each particle, then \(X'_i \sim \pi\) as well. The new population therefore has the same marginal and joint distribution as an independent P3 sample. Local birth/death moves into underrepresented histories are balanced, in expectation, by reverse moves.

Consequently, RJMCMC cannot systematically improve expected assignment KL, missing-birth frequency, or support coverage solely by being invariant.

## Empirical check: paired initial samples

A new isolated study (`scratch/g4_birth_recovery/paired_seed_study.py`) fixes a methodological issue in the earlier 100-case run: P3 and P3R previously used different initial random seeds. The new study, for each case and seed:

1. draws one P3 sample;
2. applies the RJMCMC sweep to that same sample;
3. draws an independent second P3 sample for baseline seed-to-seed variation.

Results over 4 cases and 300 seeds per case (128 particles, 3 sweeps):

- Same-initial-sample mean differences were near zero for all metrics.
- No metric showed a consistent mean or median improvement from the sweep.
- Standard deviations were not reduced by the sweep.
- The independent-sample baseline showed comparable or larger variation.

This supports the conclusion that the earlier apparent P3R improvement was finite-sample / seed variation rather than a systematic RJMCMC benefit.

## Kernel validity

The RJMCMC option kernel remains mathematically valid: detailed balance and stationarity were verified in `scratch/g4_birth_recovery/tests/test_rjmcmc.py`. The issue is not invalidity; it is that a valid invariant transition applied to exact posterior samples cannot create an expected advantage.

## Classification

Final RJMCMC verdict: `RJMCMC_CORRECT_BUT_NO_MEASURED_ADVANTAGE`.

G4 remains FAIL. No production inference code, thresholds, particle budget, or frozen artifacts were changed.
