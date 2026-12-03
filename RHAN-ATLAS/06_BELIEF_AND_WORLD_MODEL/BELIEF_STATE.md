# Belief State

**Status:** NORMATIVE · **Version:** 1.0

## Machine representation

```
B_t = (b_t^filter, s_{t-L+1:t}, m_{t-L+1}, L^refs_{1:t}, C_t, U_t, status)
```

| Part | Type | Meaning |
|---|---|---|
| `b_t^filter` | ParticleSet | current filtering posterior; authoritative |
| `s_{t-L+1:t}` | SmoothedHistory | per-epoch reweighted trajectories |
| `m_{t-L+1}` | LagBoundaryCheckpoint | normalized forward boundary |
| `L^refs` | Ledger | observation/factor ids already incorporated |
| `C_t` | ConflictRecord[] | retained conflicts |
| `U_t` | UncertaintyRecord | state/model/calibration uncertainty |
| `status` | InferenceStatus | completeness, ESS, bounds, budget |

## Entity projections

`EntitySummary` is derived from the particles and is not a second posterior:

```
p(exists)=Σ_k w_k 1[ξ_e^{(k)}=1]
p(category=s)=Σ_k w_k 1[ξ_e^{(k)}=1] π_{e,s}^{(k)} / p(exists)
spatial mean/cov = weighted mixture of particle Gaussians
```

For reporting, the mixture covariance includes between-particle spread:

```
P_e = Σ_k w_k [P_e^{(k)} + (m_e^{(k)} - m_e)(m_e^{(k)} - m_e)^T] / p(exists)
```

This is a reporting projection; the filter does not use it as a Gaussian proposal.

## Versioning

`belief_version` increments on every accepted batch, resample, rejuvenation, or
lag advance that changes the particle ensemble. A read-only snapshot is immutable
and carries the version. Caches keyed by version are invalidated on change.

## What the belief state is not

- It is not a set of class probabilities per image.
- It is not a recurrent hidden vector.
- It is not the smoothed marginal at the boundary.
- It is not a world model prediction.
