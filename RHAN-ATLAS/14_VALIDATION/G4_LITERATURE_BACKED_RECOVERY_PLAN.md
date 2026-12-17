# G4 — Literature-Backed Recovery Plan

**Date:** 2026-12-04  
**Official G4 verdict:** FAIL (unchanged)

## Guiding literature
- RBMCDA: Rao-Blackwellized MC data association with explicit birth/death processes (Särkkä et al.).
- MCMCDA: MCMC moves over assignment variables to avoid combinatorial enumeration.
- Reversible-jump MCMC: birth/death moves that change model dimension (create/remove histories).
- Resample-move / rejuvenation: MCMC over histories after resampling (Canini et al.).
- Stratified/antithetic sampling: reduce finite-sample variance at fixed N.

## Stage 0 — Already complete
- P3 exact two-epoch block sampling.
- P1 cap verification.
- P2 specification.
- P4 floor diagnostic.

## Stage 1 — RBMCDA conditioning (complete)
- Exact enumeration of association/birth-death variables.
- UKF-conditioned Gaussian states.
- Status: implemented in `scratch/g4_birth_recovery/p3_block.py`.

## Stage 2 — Reversible-jump birth/death moves (in progress)
- Add birth move: propose changing a clutter/miss choice to a birth in a retained epoch; create state; accept via RJMCMC ratio.
- Add death move: reverse.
- Target density must include birth/death process terms and factor terms.
- Deliverable: isolated module + detailed-balance test.

## Stage 3 — Stratified sampling over enumerated options
- Replace i.i.d. sampling with stratified sampling ensuring high-mass options represented at least once, with corrected weights.
- Deliverable: variant in `scratch/g4_birth_recovery/` + tests.

## Stage 4 — Evaluation
- Run paired 100/1000-case comparisons for each stage.
- Report per-det KL, assignment KL, missing births, entity coverage, runtime, memory.
- Gate promotion only under separate authorization.

## Success criteria
- Median per-det KL ≤ 0.01.
- p95 per-det KL ≤ 0.05.
- p99 per-det KL ≤ 0.10.
- Missing births substantially reduced vs baseline.
- Enumeration complete in all tested cases.
- Runtime acceptable at N=512.

## Boundaries
No production changes, no canonical config changes, no official gate rerun, no commits.