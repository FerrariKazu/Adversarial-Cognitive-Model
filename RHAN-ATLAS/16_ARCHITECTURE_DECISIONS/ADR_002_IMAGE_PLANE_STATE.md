# ADR-002 — Image-Plane 8-D Continuous State

**Status:** Accepted (initial profile; UKF details superseded/refined by ADR-012)

## Context

The initial profile is one fixed RGB camera; metric 3D and moving-camera pose are
out of scope.

## Decision

Per entity state `[u,v,log w,log h, u_dot,v_dot,(log w)_dot,(log h)_dot]` with a
timestamp-derived damped constant-velocity transition (`T_half=2.0 s`) and
heteroscedastic box measurement noise. The old `alpha=0.98` damping is removed;
see ADR-012.

## Consequences

- Positive box dimensions are guaranteed.
- No metric depth/pose claim.
- A request needing metric geometry returns `UNSUPPORTED_METRIC_GEOMETRY`.
- Multi-view structured Gaussian clusters are deferred.

## Rejected alternatives

Full 3D SE(3) state (unsupported data/calibration); pixel-only state without
motion (cannot predict).
