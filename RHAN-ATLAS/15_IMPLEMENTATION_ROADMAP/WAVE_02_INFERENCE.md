# Wave 2 — Probabilistic Inference Foundation

**Status:** PLANNING TARGET · **Version:** 1.0

## Deliverables

- Synthetic world generator (`N≤3, M≤4` for oracle cases; larger for stress).
- Exact enumeration oracle (independent).
- Murty k-best + Hungarian.
- Best-first branch-and-bound with admissible bounds.
- Particle structure, existence, birth/death, detection/clutter.
- Importance weighting, systematic resampling, 2-sweep MH.
- Square-root UKF (8-D), fixed-lag smoothing, boundary checkpoint.

## Files

`rhan_atlas/inference/{oracle,murty,branch_bound,assignment,particles,ukf,
weights,resample,mh}.py`, `rhan_atlas/belief/{filter,checkpoint,smoothing}.py`.

## Prerequisites

Wave 1 contracts frozen.

## Mathematical requirements

- `N_max` formula and residual bound in log space.
- Murty/B&B disjoint partition.
- ESS trigger; one resample per batch.
- UKF linear-case equivalence.

## Tests

P-04, P-07..P-12, P-15; V-01, V-07, V-08, V-10; F-01..F-05, F-14.

## Acceptance

G2: oracle agreement 1e-10; bound valid.
G3: UKF ≤1e-9 vs Kalman in linear case.
G4: synthetic posterior KL < 0.01.

## Resources

CPU, 512 particles, 1000 small cases; measure runtime.

## Rollback

Disable MH and smoothing; the core filter must still pass oracle tests.
