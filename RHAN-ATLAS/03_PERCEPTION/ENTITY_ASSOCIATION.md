# Entity Association

**Status:** NORMATIVE · **Version:** 1.0

## Problem

At epoch `t`, `M` detections must be assigned to the particle's active entity set
`T` (size `N`), with private birth and clutter alternatives. Assignment is global
within the epoch and conditioned on the particle's surviving entities.

## Cost matrix

For particle `k`, detection `i`, entity `e`:

```
c_{i,e} = 0.5 (z_i - h(x_e))^T S_{i,e}^{-1} (z_i - h(x_e))
        + 0.5 log|2π S_{i,e}|
        - log p_D(x_e, visibility)
        + log λ_c
        - log p_birth(z_i)
        + association_feature_cost(i,e)
```

- `S = H P H^T + R` from the entity UKF.
- `association_feature_cost` is a learned, calibrated log-likelihood ratio from
  object-token cosine and motion consistency; it is not a posterior.
- Gating: `c_{i,e} > g` removes the edge (`g` configurable, default 18.0).

## Augmented square matrix

Rows = detections + `N` birth slots + `M` clutter slots; columns = entities +
birth slots + clutter. Private alternatives ensure every detection can be
explained without forcing a false association. Invalid edges are `+inf`.

## Output

`AssociationProposal {assignment, log_weight, births[], deaths[],
missed_detections[], clutter[], feature_version}`. SS7 computes the normalized
assignment likelihood; SS3 does not.

## Existence and death

A missed detection reduces the existence likelihood through `1-p_D`; it does not
automatically kill the entity. Death requires the survival transition and the
marginal existence posterior to fall below the configured threshold, or an
explicit task termination.
