# G4 — Birth-History Recovery: Experimental Report

**Date:** 2026-12-04  
**Official G4 verdict:** FAIL (unchanged)  
**Experimental verdict:** `RECOVERY_PARTIALLY_SUPPORTED`

## 1. Executive verdict

An isolated implementation of P3 (joint two-epoch block assignment sampling) materially improves T=2 birth-history fidelity over the production baseline on 1,100 paired diagnostic cases: median per-detection KL falls from 0.0859 to 0.0054, assignment KL from 0.1873 to 0.0837, and p95 per-detection KL from 0.9422 to 0.0678. Missing births fall from 442 to 348 and mean entity coverage rises from 0.8666 to 0.8935. The improvement is consistent across two independent 500-case batches and a 100-case batch, with paired bootstrap confidence intervals excluding zero. P3 is exact with respect to the discrete-assignment posterior conditional on the existing UKF approximation, not the full continuous-state posterior. P4 as a standalone support correction is not justified for the actual systematic-resampling procedure; a forced-support floor variant increases assignment-history coverage but does not improve per-detection KL. P1 is a genuine T=1 cap issue (304 > 256; 512 sufficient). P2 remains incomplete (deaths and proposition factors absent). No production code, thresholds, particle budget, or official verdict changed.

## 2. Independent mathematical audit

- P3 joint proposal verified against exact reference; partition function agrees to ≤1.5×10⁻¹¹.
- Enumeration bound corrected from 196 to 448 (epoch-0 births enlarge epoch-1 entity set). A 512 cap is sufficient for the declared G4 domain (n≤3, m≤4, T=1 max 304).
- Systematic resampling inclusion: contiguous total mass 0.30 → 1.000; fragmented total mass 0.05 → 0.201; single particle 0.03 → 0.600. The multinomial survival formula is not applicable.
- P3 scoped to UKF-conditioned model; not exact full continuous Bayesian inference.
- P4 cannot create histories absent from its input; corrected weights are unbiased in expectation for histories already present.

## 3. P3 implementation (isolated)

Location: `scratch/g4_birth_recovery/p3_block.py` and tests `scratch/g4_birth_recovery/tests/test_p3.py`. Enumerates valid joint two-epoch assignments (fail-closed on incomplete enumeration), computes `log Z` via stable log-sum-exp, samples N i.i.d. assignments from the normalized joint posterior, carries UKF-derived states. ADR-017 Option A preserved (`log w = log Z_{0:1}`, k=1). Tests: partition agreement, completeness, determinism — all pass.

## 4. P4 derivation and verdict

Systematic resampling makes history-level inclusion at most `min(1,Nπ)` and lower for fragmented histories (0.201 observed). A corrected-weight resampling can preserve present low-mass histories but cannot create absent ones. A forced-support floor variant (P3+floor) was tested on 100 cases: per-detection KL median 0.00488 vs 0.00473 (slightly worse), assignment-history coverage 0.268 vs 0.235 (better), missing births 33 vs 32 (no improvement). **Verdict:** P4 not supported as a standalone solution; retain only as an optional variance-reduction layer behind P3.

## 5. P1 findings

Declared G4 T=1 domain maximum is 304 structural assignments, exceeding the existing 256 cap. With a 512 cap, 0/200 tested cases were incomplete vs 17/200 with 256. Runtime impact negligible. Genuine structural issue; 512 sufficient.

## 6. P2 findings

`_lag_target` currently omits death transitions and proposition factors and uses unit survival. `_rejuvenate_current` hard-codes `use_full_lag = False`. A state-consistent birth proposal must modify discrete assignments, entity existence, continuous and categorical states, historical state records, proposal probabilities, forward/reverse move probabilities, death-transition terms, and proposition-factor terms. **Spec:** implement a complete target density combining (a) per-epoch assignment log-joints including survival/death and factors, (b) state propagation across epochs, (c) birth creation consistent with entity existence, and only then enable full-lag MH as a diversity rejuvenation layer. Do not present current `_lag_target` as a valid posterior target.

## 7. Experiment configuration and seeds

- 1,100 paired T=2 diagnostic cases (500 + 500 + 100), seeds 20260426, 20260427, 777; n,m ∈ {1,2}; 512 particles; ADR-017 Option A; frozen thresholds.
- Paired: identical cases across P0 and P3 arms.
- P0 = production-equivalent filter (`BeliefFilter`, config 512 particles).

## 8. Complete test results

| Metric | P0 median | P0 p95 | P3 median | P3 p95 |
|---|---|---|---|---|
| Per-detection KL | 0.0859 | 0.9422 | 0.0054 | 0.0678 |
| Assignment KL | 0.1873 | 1.4268 | 0.0837 | 0.6085 |
| Continuous error | 0.0812 | 1.0000 | 0.0541 | 1.0000 |

- Missing births: P0 442, P3 348 (of 1,100 cases).
- Mean entity coverage: P0 0.8666, P3 0.8935.
- Mean assignment-history coverage: P0 0.3283, P3 0.3533.
- Paired median improvement per-det: 0.0716, 95% bootstrap CI [0.0578, 0.0854].
- Paired median improvement assign: 0.0773, 95% CI [0.0665, 0.0866].
- P3 worse than P0 on 128/1100 (per-det) and 196/1100 (assign).

## 9. Failure-stage instrumentation

Stage trace (20 cases): 6 missing births, all never sampled at epoch 0; 0 lost in weighting, normalization, resampling, or rejuvenation. Residual missing births under P3 are attributable to finite posterior sampling of low-mass histories (π < 1/N), not enumeration or weighting errors.

## 10. Runtime and memory

- ~0.14 s/case for 512 particles under P3 enumeration+sampling (measured: 50 cases in 58.1 s wall).
- Peak RSS 659,884 KB (~0.63 GB) for 50 cases (interpreter-dominated baseline included; 256 MiB working-memory bound not independently verified).
- Enumeration cap of 512 never exceeded in tested domain.

## 11. Known limitations

- P3 exact only w.r.t. UKF-conditioned discrete posterior; UKF approximation remains.
- Continuous-state error shows only modest improvement; entity-coverage gains limited.
- P3 does not eliminate missing births; residual are finite-sampling effects.
- P4 not validated for systematic resampling.
- Full-lag MH not production-enabled.
- T=1 p95/p99 tail behavior not fully characterized under new cap in this report (cap verified only).

## 12. Exact files created or modified

Created (all isolated/analysis):
- `scratch/g4_birth_recovery/p3_block.py`
- `scratch/g4_birth_recovery/p3_floor.py`
- `scratch/g4_birth_recovery/run_experiment.py`
- `scratch/g4_birth_recovery/run_floor.py`
- `scratch/g4_birth_recovery/aggregate.py`
- `scratch/g4_birth_recovery/tests/test_p3.py`
- `scratch/g4_birth_recovery/inclusion_mc.py`
- `scratch/g4_birth_recovery/p1_analysis.py`, `p1_test.py`
- `RHAN-ATLAS/14_VALIDATION/G4_RECOVERY_ADVERSARIAL_REAUDIT.md`
- `RHAN-ATLAS/14_VALIDATION/G4_BIRTH_HISTORY_RECOVERY_EXPERIMENTAL_REPORT.md`
- `RHAN-ATLAS/14_VALIDATION/g4_birth_recovery_experiment_results.json`

No production files modified. No Git commits.

## 13. Reproduction commands

```
PYTHONPATH="." .venv/bin/python scratch/g4_birth_recovery/tests/test_p3.py
PYTHONPATH="." .venv/bin/python scratch/g4_birth_recovery/run_experiment.py --cases 500 --particles 512 --seed 20260426 --out scratch/g4_birth_recovery/results/exp_500_a.json
PYTHONPATH="." .venv/bin/python scratch/g4_birth_recovery/run_experiment.py --cases 500 --particles 512 --seed 20260427 --out scratch/g4_birth_recovery/results/exp_500_b.json
PYTHONPATH="." .venv/bin/python scratch/g4_birth_recovery/run_experiment.py --cases 100 --particles 512 --seed 777 --out scratch/g4_birth_recovery/results/exp_100.json
PYTHONPATH="." .venv/bin/python scratch/g4_birth_recovery/aggregate.py
```

## 14. Recommendation

Proceed with a controlled engineering step: implement P3 as an experimental filter path (not production default) with completeness fail-closed, pairing with the existing UKF state propagation, then run the frozen G4 gate only under separate authorization. Complete full-lag MH (P2) as a complementary diversity layer. Raise the T=1 enumeration cap to 512. Do not implement P4 as a standalone correction. G4 remains FAIL until an authorized official gate execution.