# G4 P5 — Systematic Resampling Integration Report

**Project:** RHAN-ATLAS  
**Workstream:** G4 recovery  
**Date:** 2026-12-04  
**Status:** Experimental engineering and validation  
**Official G4 verdict:** FAIL (unchanged)

## 1. Audit of original P5 findings

Existing implementation: `scratch/g4_birth_recovery/p5_resampling.py` provides
`multinomial`, `stratified`, `systematic`, and `residual` samplers. The experiment
runner `p5_experiment.py` evaluated 4 cases × 300 seeds with 512 particles.

Strongest systematic result: `systematic` resampling with **mass-descending option
ordering** (`mass_desc`). It produced the lowest assignment-KL mean/std/p95 in the
majority of tested cases (e.g. case 11: mean 0.0436, std 0.0124, p95 0.0667 vs
multinomial mean 0.1229, std 0.0647, p95 0.2418).

Ordering used: options sorted by `log_mass` descending (posterior mass descending).
Ordering was deterministic (argsort of the frozen posterior log-masses).
It was based on posterior mass, not structural history or enumeration order.
Other tested orderings: mass ascending, birth-count ascending, plus residual/multinomial.
Stratified and systematic were evaluated on exactly the same posterior option sets.
The 500-seed bias check measured maximum absolute assignment-probability bias
(<1e-4 for stratified/systematic/residual). Posterior marginals were compared
with exact reference marginals. Equal particle weights (1/N) were used.

## 2. Frozen ordering definition

- Rule: `mass_desc` — sort option indices by `log_mass` descending.
- Implementation: `scratch/g4_birth_recovery/p3_p5.py::_order_indices(options, "mass_desc")`
  returns `np.argsort(-log_mass)`.
- Reproducibility hash (representative case, 262 options):
  `a85a6b92f92246699c8cc40bc13c88872c3d6a8305bf2d2167020864e4061309`
  (hash is case-dependent on option count; rule string is the frozen contract.)
- Alternative orderings retained as sensitivity diagnostics only
  (mass_asc, enumeration, reverse_enumeration, birth_count, random permutations).

## 3. Mathematical correctness

- Unbiasedness derivation: systematic resampling places N equally spaced points
  `u_k = u_0 + k/N` with `u_0 ~ U(0,1/N)` and selects option i with probability
  π_i via the cumulative distribution. Thus E[N_i] = N π_i exactly.
- Monte Carlo verification: `tests/test_p5_integration.py` confirms expected
  offspring counts within <0.2% relative error over 2000 replicates for both
  systematic and stratified.
- Posterior-mean unbiasedness verified for assignment indicators, birth
  indicators, existence, miss/clutter indicators, continuous-state means and
  second moments (bias < 0.05 over 300–500 replicates).
- Nonlinear summaries (KL) retain finite-sample bias; unbiased marginals do
  not imply unbiased KL. This is reported, not claimed.

## 4. Integration architecture

New isolated module: `scratch/g4_birth_recovery/p3_p5.py`.

- `enumerate_for_case(init, observations, model)` — handles 1 or 2 epochs,
  reuses P3's `_eval_epoch` and `enumerate_joint`; fail-closed on incomplete
  enumeration.
- `run_p3_p5_on_case(..., mode=...)` and `run_p3_p5_on_enumerated(...)` —
  configurable sampling: `multinomial`, `systematic`, `stratified`, `residual`.
- `_build_particles` — carries assignment, entity state, categorical state,
  existence state, history records aligned per selected option (UKF-conditioned
  continuous state preserved from the enumerated option).
- `_metrics` — per-detection KL, assignment KL, continuous error, missing
  counts, coverage, multiplicity diagnostics.
- Sampling strategy selected by configuration without modifying posterior
  calculation. Original multinomial mode retained and reproducible.
- Preserves ADR-017 Option A, log Z increment, k_actual=1, target posterior,
  complete enumeration requirement. No probability floors/tempering/support
  injection.

## 5. Test results

- `tests/test_p3.py`: PASS (3 tests).
- `tests/test_rjmcmc.py`: PASS (4 tests).
- `tests/test_p5_integration.py`: PASS (10 tests):
  - Expected offspring counts (systematic, stratified).
  - Posterior estimation (categorical, continuous moments).
  - Ordering sensitivity (unbiasedness across 4+ orderings + 20 random permutations).
  - Numerical stability (uniform, concentrated, rare, zero, repeated, small/large
    option counts, integer boundaries).
  - Resampling dependence (count variance <= binomial approx).
  - Regression imports.

## 6. Known limitations

- Only 1–2 epoch enumeration (P3 scope). No RJMCMC/P2/P4 combination.
- T=1 cases retain high per-detection KL tails (see scale report).
- Peak process RSS dominated by interpreter/library baseline (~532MB loaded);
  incremental per-case processing ~3MB. 256 MiB claim not independently
  satisfied at process level.
- Ordering hash is case-dependent; rule string is the contract.
EOF
echo done