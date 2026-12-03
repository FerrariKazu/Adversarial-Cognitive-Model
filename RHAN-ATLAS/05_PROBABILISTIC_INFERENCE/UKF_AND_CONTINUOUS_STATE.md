# Square-Root UKF and Continuous State

**Status:** NORMATIVE · **Version:** 1.1

## 1. State and model

State dimension `n=8`:

```
x = [u, v, log w, log h, u_dot, v_dot, (log w)_dot, (log h)_dot]^T
```

`(u,v)` is box centre in pixels; `w,h` are positive box dimensions; velocities are
in **pixels per second** and **log-size units per second**. The filter stores
`(m, S)` with `P = S S^T`; `S` is lower triangular. It never stores `P` alone as
the primary state.

The initial profile remains 8-D image-plane. Metric 3D and moving-camera pose are
out of scope (`UNSUPPORTED_METRIC_GEOMETRY`).

## 2. Sigma-point parameters

The central covariance weight of the standard scaled UKF is

```
W_c^0 = λ/(n+λ) + (1 - α² + β)
```

With `α=1e-3`, `n=8`, `κ=0`, this is approximately `-999996`, which cannot be
used as a square-root weight. The blueprint commits to a non-negative-covariance
parameter set:

```
n = 8, κ = 0, α = 0.9, β = 2
λ = α²(n+κ) - n = -1.52
n + λ = 6.48
c = sqrt(n+λ) = 2.545584...
W_m^0 = λ/(n+λ) = -0.2345679...
W_c^0 = W_m^0 + 1 - α² + β = 1.9554321...
W_m^i = W_c^i = 1/(2(n+λ)) = 0.07716049...   i=1..2n
```

All covariance weights are non-negative:

```
W_c^0 = 1.9554 > 0
W_c^i = 0.07716 > 0
```

`W_m^0` is negative. That is allowed: the mean is a direct weighted sum
`m^- = Σ W_m^i X_i`, and negative mean weights do not enter a QR factorization.
Only covariance weights enter `D_i = sqrt(W_c^i)(X_i - m^-)`, so no signed QR is
needed.

### Why this interval

For `β=2`, `κ=0`, `n=8`:

```
W_c^0 = 4 - α² - 1/α²
```

`W_c^0 >= 0` iff `α² + 1/α² <= 4`, i.e.
`α ∈ [sqrt(2-sqrt(3)), sqrt(2+sqrt(3))] ≈ [0.5176, 1.932]`.
The committed value `α=0.9` is interior. A config outside this interval is rejected
with `CONFIG_UKF_WEIGHT`; it is not silently clamped.

This is a committed, testable parameter set, not a claim that `α=0.9` is optimal
for every dataset. The test harness checks non-negativity and linear-Gaussian
equivalence.

## 3. Sigma points

```
X_0 = m
X_i = m + c S[:,i],          i=1..n
X_{i+n} = m - c S[:,i],      i=1..n
```

where `S[:,i]` is the `i`-th column of the lower-triangular square root.

## 4. Prediction

1. Propagate each sigma point through `f(·, Δt)`:
   `Y_i = f(X_i, Δt)`.
2. `m^- = Σ_i W_m^i Y_i`.
3. Form the weighted deviations
   `D_i = sqrt(W_c^i) (Y_i - m^-)`, `i=0..2n`.
4. Obtain the process-noise square root `S_Q` with `Q = S_Q S_Q^T`.
5. Compute the lower-triangular square root

```
S^- = qr_lower([D_0, ..., D_2n, S_Q])
```

where `qr_lower(A)` is defined by:

```
Q, R = qr(A^T)          # A is n x L, R is n x n upper
R = R @ diag(sign(diag(R)))   # make diagonal non-negative
S = R^T                  # lower triangular
```

Then `S^- (S^-)^T = A A^T = P^-`, up to roundoff. `S^-` is symmetrized only for
diagnostics; the filter keeps the triangular factor.

## 5. Update

1. Regenerate sigma points from `(m^-, S^-)`.
2. Propagate through `h`; compute `z^- = Σ W_m^i Z_i`.
3. `D_z,i = sqrt(W_c^i)(Z_i - z^-)`.
4. `S_z = qr_lower([D_z,0, ..., D_z,2n, S_R])`.
5. Cross-covariance
   `P_xz = Σ_i W_c^i (X_i - m^-)(Z_i - z^-)^T`.
6. Gain by triangular solves:
   `K = (P_xz / S_z^T) / S_z`, i.e.
   solve `S_z^T A^T = P_xz^T` for `A`, then solve `S_z K^T = A^T` for `K^T`.
7. Mean: `m = m^- + K (z - z^-)`.
8. Posterior square root by QR, **not** by Cholesky downdate:

```
S = qr_lower([D_x - K D_z, K S_R])
```

where `D_x,i = sqrt(W_c^i)(X_i - m^-)` and `S_R` is the measurement-noise square
root. This realizes
`P = (I-KH)P^-(I-KH)^T + K R K^T` for the computed gain and avoids the
`cholupdate(..., '-')` failure mode entirely.

No signed QR and no Cholesky downdate are used in the active algorithm.

## 6. Innovation likelihood

```
log p(z | x) = -0.5 (z - z^-)^T P_z^{-1} (z - z^-)
               - Σ_i log diag(S_z)_i - 0.5 d log(2π)
```

Use triangular solves; never form `P_z^{-1}` explicitly. The log-determinant is
counted here once and is not repeated in a quality or reliability term.

## 7. Timestamp-derived transition and damping

Let `t_k` be the capture timestamp of the current epoch and `t_{k-1}` the previous
epoch:

```
Δt = (t_k - t_{k-1}) / 1e9          # seconds
```

`Δt < 0` is `TIME_UNCERTAIN`; `Δt = 0` is allowed and yields an identity
transition. A configured maximum gap (`lag_seconds`) is a failure condition, not a
silent clamp.

Damping is separate from elapsed time. Define

```
T_half = velocity_damping_half_life_s = 2.0 s
λ      = ln(2) / T_half
d(Δt)  = exp(-λ Δt)
g(Δt)  = (1 - d(Δt)) / λ            if λ > 0
       = Δt                         if λ = 0
```

`d` is the fraction of velocity retained over the interval; `g` is the integrated
displacement per unit initial velocity. The transition is:

```
x_t = F(Δt) x_{t-1} + w_t

F(Δt) = [[ I4,  g(Δt) I4 ],
         [ 0,   d(Δt) I4 ]]
```

Properties:

```
Δt = 0      -> F = I
λ = 0       -> d = 1, g = Δt, ordinary constant velocity
λ > 0       -> velocity decays; displacement is the exact integral of
               v(s) = v_0 exp(-λ s) over [0, Δt]
```

The old `α=0.98` position multiplier is removed. `α` is no longer used for
damping; it appears only in the UKF sigma-point parameters.

## 8. Process and measurement noise

Process noise:

```
Q(Δt) = blockdiag( q_pos Δt I4, q_vel (1 - d(Δt)²) I4 )
```

`q_pos` and `q_vel` are spectral densities stored in the model artifact. `Q` is
PSD; `S_Q = chol(Q + 1e-12 I)` with a logged jitter if needed. `Q(0)=0` up to the
jitter.

Measurement:

```
z = [u, v, log w, log h]^T + v
H = [I4, 0]
R = diag(exp(logvar_u), exp(logvar_v), exp(logvar_logw), exp(logvar_logh))
```

`R` comes from the geometry-uncertainty head, floored at `1e-6` and capped at
`1e6` (matching `GEOMETRY_AND_MOTION.md`). The floor prevents numerical collapse;
the cap prevents an uninformative measurement from being treated as infinite
precision.

## 9. Numerical safeguards

- `S` remains lower triangular with a non-negative diagonal.
- A diagonal entry below `1e-12` or a condition number above `1e12` is
  `NUMERICAL`; the update is rejected and the state is left unchanged.
- Jitter `Q` by `1e-9 I` only if the Cholesky of `Q` fails; log the jitter.
- All triangular solves use `scipy.linalg.solve_triangular`.
- No in-place aliasing of sigma-point arrays.
- A failed update never silently substitutes the measurement or the prior mean.

## 10. Verification

- `W_c^i >= 0` for all `i` at the committed parameters.
- Linear-Gaussian special case matches a Kalman filter to `1e-9` for mean and
  covariance.
- QR-only update matches the Kalman covariance to `1e-9`.
- `F(0)=I`; `λ=0` gives `F=[[I,ΔtI],[0,I]]`; damped displacement matches the
  analytic integral.
- Normalized innovation squared lies in the chi-square interval over repeated
  synthetic runs.
- A singular or non-PSD input produces `NUMERICAL`, not a fabricated factor.

Harness: `14_VALIDATION/harness/ukf_check.py`.
