# G4 — Birth-History Recovery: Adversarial Re-Audit

**Date:** 2026-12-04  
**Status:** G4 remains **FAIL**. Analysis only; no production changes.

## 1. P3 mathematical correctness

**Verified:** the joint proposal

```
q(a0,a1 | x_-1,z0,z1) ∝ p(a0|x_-1)p(z0|a0,x_-1)p(a1|x0(a0))p(z1|a1,x0(a0))
```

accounts for epoch-0 and epoch-1 assignment priors and observation likelihoods, birth transitions (birth existence log + birth-state UKF update), death/survival logs, and miss/clutter terms. Epoch-1 active entity set correctly depends on epoch-0 births and deaths (surviving entities plus births).

**Continuous-state scope (important correction):** P3 is exact with respect to the *discrete-assignment posterior conditional on the existing UKF approximation*, not with respect to the full underlying continuous-state Bayesian posterior. The UKF is an approximation of the per-entity Gaussian update; P3 does not integrate over continuous states and does not remove that approximation. It must not be described as exact full Bayesian inference.

**Factors:** the current test model has no proposition factors. In production, factor marginals must be applied per epoch inside the joint evaluation, matching `_apply_assignment` (factor update applied after the continuous/discrete choice). Omitting them would make the joint target inconsistent.

**Partition function:** `_logsumexp` over all enumerated joint pairs. **Confirmed exact** against `exact.log_partition` to ≤1.5×10⁻¹¹ on 100 cases.

**Weight increment:** `log w = log Z_{0:1}`, `k_actual = 1`, consistent with ADR-017 Option A. No `+log K_actual` or Γ term.

## 2. Enumeration completeness

Independent count check across G4-sized domains (`m` detections, `n` initial entities, births ≤ `m`):

- Epoch-0 structural count: at most `count_formula(m,n)`.
- Epoch-1 structural count (active up to `n+m`): at most `count_formula(m, n+m)`.
- For `m=2, n=2`: epoch-0 ≤ 14, epoch-1 ≤ 32, product ≤ **448**.

The design report's bound of 196 (`14²`) is **incorrect** after epoch-0 births enlarge the epoch-1 entity set. A cap of 512 is sufficient for the declared G4 domain (`m≤2, n≤2`), but the implementation must check `result.complete` and fail closed on truncation. The isolated prototype does this (it records `n_options` and stops the case if enumeration is incomplete).

## 3. Systematic-resampling inclusion (corrected)

Monte Carlo (100,000 trials) against the actual `systematic_indices` formula `(draw + arange(N))/N`:

| History type | Total mass | Inclusion probability | `min(1,Nπ)` |
|---|---|---|---|
| Contiguous block (6 particles) | 0.30 | 1.000 | 1.000 |
| Fragmented (5 particles, scattered) | 0.05 | **0.201** | 1.000 |
| Single particle | 0.03 | 0.600 | 0.600 |

**Consequence for P4:** a fragmented history with total mass above `1/N` can still be missed with high probability. P4's floor operates on existing particles only and cannot recover an absent history; it also cannot fix fragmentation-induced misses unless the history is already present.

## 4. Discrepancies vs. previous report

1. Enumeration bound 196 → corrected to 448.
2. Multinomial survival formula `1-(1-π)^N` → replaced by systematic-resampling inclusion analysis (§2.2 of P3 validation doc and §3 here).
3. P3 exactness claim scoped to UKF-conditioned model, not full continuous posterior.

## 5. Unresolved assumptions

- Behavior of P3 when proposition factors are present (not exercised in test model).
- Memory bound (256 MiB) not independently verified.
- Full-lag MH target completeness (deaths/factors) not implemented.

No assumption that failed audit is retained silently.