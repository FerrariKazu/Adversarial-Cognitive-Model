# Active Perception

**Status:** NORMATIVE · **Version:** 1.0

## Sensing action

A sensing action creates a genuinely new observation: request an image, move the
camera, change exposure, observe longer, select another sensor, request a modality.

```
SensingAction {
  action_id, type, parameters, expected_observation_model,
  cost, risk, information_value, budget_after, provenance
}
```

## Value

```
VOI(a) = E_{o~p(o|a,B)} [ max_d E_{S~B'} L(d,S) ] - max_d E_{S~B} L(d,S) - cost(a) - risk(a)
```

The expectation is over the predicted observation and the updated belief `B'`.
If the outcome model is uncalibrated, the VOI is `PROVISIONAL` and cannot justify
an autonomous action.

## Policy

- Ask only when `VOI > 0` and the budget allows.
- At most two consecutive active requests per task episode.
- A request must name the proposition it is expected to resolve.
- A refused/unavailable request is recorded; it is not silently retried forever.

## Separation from computation

A sensing action adds an observation record and an acquisition id. A computation
action does not. This distinction is enforced in the audit schema.
