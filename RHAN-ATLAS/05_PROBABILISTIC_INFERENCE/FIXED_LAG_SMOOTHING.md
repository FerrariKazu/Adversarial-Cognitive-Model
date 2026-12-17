# Fixed-Lag Smoothing

**Status:** NORMATIVE · **Version:** 1.0

## Lag

`L = 30` epochs, capped at `2.0 s` capture time. The lag is a sliding window of
particle trajectories and per-epoch sufficient statistics.

## Smoothed marginal

For epoch `τ` with `t - L + 1 ≤ τ ≤ t`:

```
p(S_τ | O_{1:t}) ≈ Σ_k w_{t|τ}^{(k)} δ_{S_τ^{(k)}}
log w_{t|τ}^{(k)} = log w_τ^{(k)} + Σ_{u=τ+1..t} log p(O_u | S_u^{(k)}, ...)
```

- Factors with epoch `≤ τ` are already incorporated in `w_τ`; do not re-apply.
- Only factors in `(τ, t]` are used for the smoothing reweight.
- If a particle's ancestor at `τ` is not in the stored lag, the trajectory is
  invalid for that `τ` and is excluded with a count in the audit.
- The smoothed weights are normalized per `τ`.

## Particle degeneracy

Ancestry-based smoothing degenerates as `t-τ` grows. The implementation records
the number of unique ancestors at `τ`; if `< N/10`, the smoothed marginal is
flagged `LOW_DIVERSITY` and must not be used for a confident decision.

## What smoothing is not

- It is not a second posterior update.
- It is not a future-conditioned marginal used as a forward checkpoint.
- It does not retroactively change the audit record of the earlier epoch.

## Determinism

The smoothing pass consumes no new randomness. Given the same lag history and
weights, the output is bit-identical.
