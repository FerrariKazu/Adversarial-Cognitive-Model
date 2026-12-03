# ADR-012 — UKF Sigma Points and Damping

**Status:** Accepted

## Context

The UKF must avoid negative covariance weights and unstable damping.

## Decision

Use `n=8, alpha=0.9, beta=2, kappa=0`, giving nonnegative covariance weights.
The negative mean weight is applied directly and is not passed through QR. No
signed QR or Cholesky downdate is used. The posterior square root is computed by
QR on `[D_x - K D_z, K S_R]`. Transition damping uses timestamp-derived `Delta t`
with half-life `T_half=2.0 s`: `d=exp(-lambda Delta t)`, `g=(1-d)/lambda`,
`F=[[I4, g I4],[0, d I4]]`. Velocities are per second. The old `alpha=0.98`
damping is removed.

## Consequences

- `W_c^0≈1.9554`, `W_c^i≈0.07716`.
- Measurement noise is floored and capped as configured.
- Process noise uses `Q = diag(0,0,0,0, 1e-3, 1e-3, 1e-4, 1e-4)`.

## Rejected alternatives

Signed QR/Cholesky downdate; fixed `alpha=0.98` damping; treating negative mean
weight as a covariance weight.
