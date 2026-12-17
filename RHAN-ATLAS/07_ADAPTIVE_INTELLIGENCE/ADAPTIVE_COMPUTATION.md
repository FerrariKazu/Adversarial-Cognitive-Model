# Adaptive Computation

**Status:** NORMATIVE · **Version:** 1.0

## Computation action

A computation action reprocesses existing observations: high-resolution crop, more
association hypotheses, additional geometric processing, more particles, model
refinement.

```
ComputationAction {
  action_id, type, target_observation_ids[], expected_gain,
  cost, risk, budget_after, creates_new_observation: false
}
```

`creates_new_observation` is always `false`.

## Value

```
VOC(c) = E[ΔL_decision | c, B] - cost(c) - risk(c)
```

The gain must be estimated from a validated refinement model. A refinement that
merely produces a different answer without a measured loss reduction has zero
expected value.

## Budget

- At most three optional refinements per observation epoch.
- Each refinement is audited with its target, cost, and outcome.
- Budget exhaustion is visible in the decision output (`budget.exhausted=true`).
- Refinement results are new factors on the same observation, not new witnesses.

## Anti-double-counting

A refined factor replaces the original factor for the same proposition and
observation (`supersedes` link); it does not add a second independent factor.
