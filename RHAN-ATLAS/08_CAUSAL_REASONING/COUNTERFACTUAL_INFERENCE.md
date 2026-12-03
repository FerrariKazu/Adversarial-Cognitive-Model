# Counterfactual Inference

**Status:** NORMATIVE (contract) / DEFERRED · **Version:** 1.0

## Three steps

1. **Abduction:** infer exogenous noise `U` from the observed evidence and the
   SCM, giving a posterior over `U`.
2. **Action:** apply `do(X=x')` by graph surgery.
3. **Prediction:** propagate `U` and the intervened equations to get `Y_{x'}`.

## Output

`CounterfactualResult {query, distribution, identification_status, assumptions,
uncertainty, scm_version}`.

## Requirements

- Abduction must use the same belief/evidence semantics; it may not invent
  evidence.
- If the noise posterior is not identified, return bounds or `NOT_IDENTIFIED`.
- Counterfactual results are explanatory, not observational; they never enter the
  observation store.
- A counterfactual is not a prediction of a future observation under the current
  policy.
