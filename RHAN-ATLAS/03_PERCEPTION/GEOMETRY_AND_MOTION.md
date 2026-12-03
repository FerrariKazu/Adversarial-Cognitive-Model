# Geometry and Motion

**Status:** NORMATIVE · **Version:** 1.1

## State

Per entity, per particle:

```
x = [u, v, log w, log h, u_dot, v_dot, (log w)_dot, (log h)_dot]^T   (8-D)
```

`(u,v)` is box centre in pixels; `w,h` are positive box dimensions; dots are
per-second velocities. The state remains 8-D image-plane; metric 3D is out of
scope.

## Timestamp-derived transition

`Δt` is derived from capture timestamps:

```
Δt = (capture_start_ns(t) - capture_start_ns(t-1)) / 1e9
```

`Δt < 0` is `TIME_UNCERTAIN`. `Δt = 0` yields an identity transition.

Damping is not elapsed time. Damping is parameterized by a velocity half-life:

```
T_half = 2.0 s                       # PROVISIONAL
λ = ln(2) / T_half
d = exp(-λ Δt)                       # velocity retention
g = (1 - d) / λ                      # integrated displacement per unit velocity
F(Δt) = [[I4, g I4],
         [0,  d I4]]
x_t = F(Δt) x_{t-1} + w_t
```

`λ=0` gives `d=1, g=Δt`, the ordinary constant-velocity model. The old
position-only `α=0.98` multiplier is removed. `α` is reserved for UKF sigma points
and must not be reused as a damping coefficient.

## Process noise

```
Q(Δt) = blockdiag(q_pos Δt I4, q_vel (1 - d²) I4)
```

`q_pos` and `q_vel` are estimated from training residuals and stored in the model
artifact. `Q` is PSD; a small jitter is used only if Cholesky fails and is logged.

## Measurement

```
z = [u, v, log w, log h]^T + v_t
H = [I4, 0]
R = diag(exp(logvar_u), exp(logvar_v), exp(logvar_logw), exp(logvar_logh))
```

`R` comes from the geometry-uncertainty head, floored at `1e-6` and capped at
`1e6`. These bounds match `UKF_AND_CONTINUOUS_STATE.md`; no document may use a
different floor or cap.

## Constraints

- `w,h > 0` enforced by the log parameterization.
- Boxes clipped to the image plane only for display; the state keeps unclipped
  estimates with a flag.
- No metric depth or 3D pose in the initial profile. A request that needs metric
  geometry must return `UNSUPPORTED_METRIC_GEOMETRY`.
