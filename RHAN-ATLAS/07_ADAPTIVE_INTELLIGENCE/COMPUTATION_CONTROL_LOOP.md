# Computation Control Loop

**Status:** NORMATIVE · **Version:** 1.0

```
observe → update belief → assess uncertainty/conflict
        → compute decision risk
        → if risk high:
             evaluate computation refinements (≤3)
             evaluate sensing requests (≤2)
             choose the higher validated value
        → apply chosen action
        → if computation: add/replace factor, revise belief, re-decide
        → if sensing: request/acquire, new observation, new epoch
        → else: decide/abstain
```

## Stop conditions

- Decision risk below threshold.
- Budget exhausted.
- No action has positive validated value.
- Safety constraint forbids action.
- Inference status is `FAILED`.

## Failure

If a refinement fails, the belief is unchanged and the failure is audited. If a
sensing request cannot be satisfied, the system abstains or escalates; it does not
fabricate an observation.
