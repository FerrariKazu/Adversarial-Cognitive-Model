# Intervention Model

**Status:** NORMATIVE (contract) / DEFERRED · **Version:** 1.0

## Query

```
p(Y | do(X=x), E)
```

`E` is the available evidence. The answer is valid only under the SCM's
identification assumptions.

## Implementation

1. Locate the SCM and verify `supported_scope`.
2. Apply the intervention by replacing the structural equation for `X` with `x`
   (graph surgery).
3. Propagate through the remaining equations / compute the truncated
   factorization.
4. Condition on `E` using the belief/evidence interface.
5. Return the distribution plus `identification_status`.

## Identification status

`IDENTIFIED`, `PARTIALLY_IDENTIFIED` (bounds), `NOT_IDENTIFIED`, `OUT_OF_SCOPE`.

## Separation

- `do(camera_move)` changes what can be observed; it does not change the physical
  object.
- `do(object_move)` changes the world.
- A predictive model `p(Y|X)` is not an intervention model and may not be used as
  one.

## Validation

A causal claim requires an intervention experiment or a clearly justified natural
experiment. Predictive accuracy alone never validates an intervention effect.
