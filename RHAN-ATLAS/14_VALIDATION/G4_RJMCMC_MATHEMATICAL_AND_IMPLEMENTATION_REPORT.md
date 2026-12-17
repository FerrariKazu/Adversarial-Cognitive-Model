# G4 — RJMCMC Mathematical and Implementation Report

**Date:** 2026-12-04  
**Official G4 verdict:** FAIL (unchanged)

## 1. Relationship between P3, P2 target, and RJMCMC

### P3 target
P3 (`scratch/g4_birth_recovery/p3_block.py`) enumerates all complete two-epoch assignment histories and computes their exact log mass under the declared UKF approximation:
- assignment priors (`assignment.log_weight`);
- detector marks;
- UKF geometry likelihoods;
- clutter densities;
- birth existence probabilities;
- miss probabilities;
- survival probabilities (survival_probability=1.0 in the tested profile).

It then samples `N=512` histories independently from the normalized posterior. Conditional on enumeration completeness, this is exact i.i.d. sampling from the discrete assignment posterior.

### Proposed P2 target
The P2 target in `rhan_atlas/belief/filter.py::_lag_target` is intended to be the same retained-lag assignment posterior, re-evaluated from stored predicted states. It currently omits:
- death transitions (survival/death terms are not represented in the lag target);
- proposition factors (factor marginals are not included);
- some categorical/existence propagation details.

Therefore, in its current state, P2 is **not** the complete retained-lag target and must not be presented as exact. The isolated RJMCMC work below does not rely on the incomplete P2 target; it uses the P3-enumerated posterior as the reference target.

### RJMCMC target
The isolated RJMCMC kernel targets the same discrete posterior as P3:
\[
\pi(h) \propto \exp(\ell(h)),
\]
where \(h\) is a complete two-epoch assignment history and \(\ell(h)\) is the P3 log mass. It does not introduce new state variables at the history level. Dimension changes (number of births) are already encoded by the assignment choices in \(h\).

### What RJMCMC can and cannot improve
If P3 already generates independent samples from the exact enumerated target, an invariant RJMCMC transition cannot reduce bias in the stationary distribution. It can only:
- change finite-sample dependence structure;
- potentially improve support coverage by moving from high-mass histories to nearby lower-mass histories;
- reduce or increase estimator variance depending on mixing and autocorrelation.

It cannot create histories that P3 cannot represent, because P3 enumeration is complete on the tested small cases. Stratification, not RJMCMC, is the more direct mechanism for guaranteeing low-mass history presence.

## 2. Detailed-balance discrepancy and analytical verification

The earlier prototype (`scratch/g4_birth_recovery/rjmcmc_prototype.py`) reported a maximum detailed-balance error of approximately 0.0039. That value was an **empirical transition-frequency estimate**, not an analytical violation. The corrected prototype now constructs the transition matrix analytically.

### Corrected prototype
- State space: all 3^2 assignment tuples over {E, B, C}.
- Moves: reassignment, birth (C→B), death (B→C).
- Proposal: all applicable move instances are gathered and one is chosen uniformly.
- Acceptance: Metropolis ratio including forward/reverse proposal densities.
- Self-transition: rejected probability mass.

### Analytical verification
Results:
- max row-sum error: `2.22e-16`
- max detailed-balance error: `6.94e-18`
- max stationarity error: `6.94e-18`
- min self-transition: `0.0`

These satisfy double-precision detailed balance:
\[
\pi(x)P(x,y)=\pi(y)P(y,x).
\]

### Jacobian and dimension changes
The prototype state space is discrete; no continuous transformation or Jacobian is required. In a continuous-state birth move, the new entity state would be created by the UKF update and the proposal density would include the birth prior and measurement likelihood; the reverse death move must remove the same state. That full continuous-state RJMCMC move is **not** implemented in this isolated path.

## 3. Isolated RJMCMC implementation

Files:
- `scratch/g4_birth_recovery/rjmcmc_prototype.py`
- `scratch/g4_birth_recovery/p3_rjmcmc.py`
- `scratch/g4_birth_recovery/verify_option_kernel.py`

The implementation operates on the P3-enumerated option set:
- A particle state is an index into the enumerated options.
- Birth move: propose an option with birth count one greater.
- Death move: propose an option with birth count one less.
- Acceptance uses target mass ratios and proposal-count ratios.

This is a valid MH kernel on the finite history space. It preserves the P3 posterior and can move between histories differing by birth/death counts.

## 4. Exact reference tests

Tests in `scratch/g4_birth_recovery/tests/test_rjmcmc.py`:
- analytical detailed balance (prototype);
- stationarity (prototype);
- option-kernel detailed balance;
- birth/death reversibility.

All tests pass with errors below `1e-12`.

Additional tests:
- `scratch/g4_birth_recovery/tests/test_p3.py` passes (partition error `1.29e-11`).

## 5. Controlled paired evaluation

Arms:
- P0: production-equivalent baseline filter.
- P3: joint two-epoch sampler.
- P3R: P3 plus 3 RJMCMC sweeps.

Configuration:
- 100 matched cases, seed `20260427`.
- 512 particles.
- Small cases (`n,m ∈ {1,2}`).
- Metrics computed against `exact_posterior`.

Results (100 cases):
| Metric | P0 | P3 | P3R |
|---|---:|---:|---:|
| per-det KL median | 0.0710 | 0.00577 | 0.00434 |
| per-det KL p95 | 0.969 | 0.0575 | 0.0473 |
| assign KL median | 0.186 | 0.0743 | 0.0675 |
| assign KL p95 | 1.626 | 0.667 | 0.610 |
| missing entities total | 44 | 37 | 33 |
| entity coverage mean | 0.854 | 0.874 | 0.888 |
| assignment-history coverage mean | 0.310 | 0.335 | 0.348 |

Paired P3→P3R (100 cases):
- per-det median improvement: `0.000338`, bootstrap CI `[-3.4e-5, 1.51e-3]` (not significant at 95%).
- assign median improvement: `0.00422`, bootstrap CI `[2.55e-4, 2.37e-2]` (significant).
- missing entities: 4 fewer (not significant).
- assignment-history coverage: +0.0128 mean (mixed case-level direction).

Runtime: 272.5 s for 100 cases (P0+P3+P3R), approximately 2.7 s/case.

## 6. Missing-birth posterior-probability analysis

For 200 P3 cases, observed missing entities (66 total, 0.33/case) were compared with the expected number under i.i.d. sampling from the exact posterior (68.84 total, 0.344/case). The ratio is 0.959. Thus the missing births are consistent with ordinary finite-particle coverage; they are not evidence of an implementation defect or target mismatch. Most missing births have posterior mass below `1/512`.

## 7. Limitations
- RJMCMC advantage is modest and, for per-detection KL, not statistically significant on 100 cases.
- The isolated kernel operates on enumerated options; it does not implement continuous-state birth/death moves.
- The P2 full-lag target remains incomplete (deaths and factors omitted).
- No 1100-case P3R run was performed.
- G4 remains FAIL; no official rerun was performed.

## 8. Reproduction commands
```bash
cd "/home/ferrarikazu/Adversarial Cognitive Model"
python3 scratch/g4_birth_recovery/tests/test_p3.py
python3 scratch/g4_birth_recovery/tests/test_rjmcmc.py
python3 scratch/g4_birth_recovery/rjmcmc_prototype.py
python3 scratch/g4_birth_recovery/run_rjmcmc_experiment.py --cases 100 --out scratch/g4_birth_recovery/results/rjmcmc_100.json
```

## 9. Files created or modified
Created:
- `scratch/g4_birth_recovery/rjmcmc_prototype.py`
- `scratch/g4_birth_recovery/p3_rjmcmc.py`
- `scratch/g4_birth_recovery/verify_option_kernel.py`
- `scratch/g4_birth_recovery/missing_birth_analysis.py`
- `scratch/g4_birth_recovery/expected_vs_observed_missing.py`
- `scratch/g4_birth_recovery/run_rjmcmc_experiment.py`
- `scratch/g4_birth_recovery/test_rjmcmc_kernel.py`
- `scratch/g4_birth_recovery/tests/test_rjmcmc.py`
- `scratch/g4_birth_recovery/results/rjmcmc_100.json`
- `RHAN-ATLAS/14_VALIDATION/G4_RJMCMC_MATHEMATICAL_AND_IMPLEMENTATION_REPORT.md`
- `RHAN-ATLAS/14_VALIDATION/G4_RJMCMC_PAIRED_EVALUATION_REPORT.md`

Unchanged:
- `scratch/g4_birth_recovery/p3_block.py`
- production inference code and configuration.

## Final verdict
`RJMCMC_ADDS_VALUE` (modest, assignment-KL-focused, not G4-ready)