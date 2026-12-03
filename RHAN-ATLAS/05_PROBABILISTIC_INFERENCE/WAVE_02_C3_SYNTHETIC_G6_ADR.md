# ADR — Synthetic G6 Acceptance Definition (`G6-S`)

**Status:** PROPOSED — not a gate pass · **Date:** 2026-11-26  
**Related:** `ACCEPTANCE_MATRIX.md` (G6), `PROBABILISTIC_VALIDATION.md` (V-01..V-10)

## 1. Decision

Define a synthetic acceptance track `G6-S` that is **separate** from the
real-data acceptance track `G6-R`. `G6-S` validates the probabilistic inference
machinery (UKF, FL-RBPF, smoothing, checkpointing, MH) against independent
references on controlled synthetic data. `G6-R` validates the full perception
pipeline on real CO3D data and remains blocked on G5.

`G6-S` is a **proposed** acceptance definition. It is not a claim that any
threshold was met. `G6-R` is unchanged and remains NOT RUN.

## 2. Scope of `G6-S`

`G6-S` covers:
- G3: 8-D square-root UKF agreement with an independently implemented dense
  Kalman filter (NEES protocol below).
- G4: FL-RBPF posterior agreement with an independent exact reference on small
  discrete assignment problems (KL protocol below).
- Checkpoint resume equivalence.
- Fixed-lag smoothing marginal agreement.
- MH rejuvenation proposal distribution and acceptance sanity.

`G6-S` does **not** cover:
- Any real-data detection, factor, or calibration claim.
- Any threshold that requires trained perception heads.
- Any claim about color, visibility, or existence probabilities on real data.

## 3. G3 NEES protocol (precise)

- Trials: 2000 independent Monte Carlo trials.
- State dimension: 8 (position + velocity per axis).
- Degrees of freedom per trial: 8.
- Aggregation: average NEES over trials, compared against the
  `χ²(8)/8` central value (1.0) with a 95% confidence interval derived from
  `χ²(8N)/(8N)` where N=2000.
- Coverage: proportion of trials whose NEES falls inside the per-trial
  `χ²(8)` 95% interval [χ²_{0.025}(8), χ²_{0.975}(8)] must lie inside a
  binomial 95% interval for p=0.95, N=2000.
- Mean and covariance agreement tolerance 1e-9 is necessary but not sufficient;
  NEES consistency is the acceptance criterion.
- Independent reference: `kalman_reference.py` (dense Kalman), not UKF internals.

## 4. G4 KL protocol (precise)

- Cases: 1000 fixed-seed synthetic cases, N ≤ 3 entities, M ≤ 4 detections.
- Restrict to cases with N_max ≤ 64 for exact enumeration; report any
  truncation separately.
- T=1 for all 1000 cases; T=2 subset with N ≤ 2, M ≤ 2.
- KL direction: `KL(P_exact || P_filter)` (reference || filter), non-negative.
- Zero-probability treatment: add ε = 1e-12 to every category before
  renormalization; report the number of support failures separately.
- Tail performance: report median, p95, p99, and maximum KL; no single
  aggregate may hide bad cases.
- Thresholds (proposed, not frozen): median < 0.01, p95 < 0.05, p99 < 0.10,
  zero support failures.
- Quantities validated by the existing discrete oracle:
  - Existence pattern (≤ 2^N categories).
  - Per-detection assignment marginal (≤ N+2 categories).
  - Full assignment history KL with explicit ε-smoothing and support-failure
    accounting.
  - Continuous mean/covariance against the exact reference where applicable.
- The existing oracle does **not** independently solve the full continuous
  finite-horizon FL-RBPF. An independent exact reference enumerating assignment
  histories and using dense Kalman marginals is required; this is
  `flrbpf_reference.py` (to be built in C1-C).
- If the independent reference is unavailable, G4 is reported as NOT RUN for
  the continuous quantities and only the discrete quantities are validated.

## 5. Real-data track (`G6-R`)

Unchanged. Blocked on G5 completion. No threshold changes. No test data access.

## 6. Status

- `G6-S`: PROPOSED (definition only; no pass claimed).
- `G6-R`: NOT RUN (blocked on G5).
- All 16 ambitions remain in scope.
