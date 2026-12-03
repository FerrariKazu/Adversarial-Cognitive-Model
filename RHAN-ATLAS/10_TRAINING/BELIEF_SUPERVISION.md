# Belief Supervision

**Status:** NORMATIVE (contract) / PROVISIONAL · **Version:** 1.0

## Purpose

Train upstream factor/transition models so that the resulting posterior matches an
exact reference on small, fully enumerable problems.

## Reference construction

- Synthetic worlds with `N ≤ 3` entities, `M ≤ 4` detections, known transitions.
- Exact enumeration of all assignments and states.
- Reference posterior computed independently of the optimized filter
  (`14_VALIDATION/EXACT_ENUMERATION_ORACLE.md`).

## Objective

```
L_belief = KL(q_ref || q_θ)  or  -Σ q_ref log q_θ
```

Only on problems where `q_ref` is exact and the support matches.

## Constraints

- Do not manufacture a reference posterior from a trained model.
- Do not supervise the filter's discrete enumeration with gradients.
- Do not use belief supervision to replace explicit likelihood semantics.
- Do not claim a real-data belief improvement from synthetic supervision alone.

## Status

V3 found belief supervision did not establish a general advantage; V3.1's mixture
failed. This blueprint keeps the contract but marks the capability `PROVISIONAL`.
