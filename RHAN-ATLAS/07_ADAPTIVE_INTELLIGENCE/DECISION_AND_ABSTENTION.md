# Decision and Abstention

**Status:** NORMATIVE · **Version:** 1.0

## Policy

```
d* = argmin_{d ∈ D} E_{S~B}[L(d,S)]
```

subject to safety, coverage, and eligibility constraints.

## Outputs

`Decision {decision_id, task, choice, posterior, expected_loss, calibration_version,
belief_version, conflict_ids, evidence_sufficiency, inference_status, budget,
abstained, escalation, limitations[]}`.

## Abstention

Abstain when any of:
- expected loss of the best action exceeds the task threshold;
- conflict severity exceeds the threshold;
- inference is `INCOMPLETE/FAILED` beyond the tolerated bound;
- calibration is missing for a probability used in the loss;
- a required modality/geometry is `UNSUPPORTED`;
- safety eligibility fails.

## Separation

Posterior probability ≠ calibration ≠ evidence sufficiency ≠ decision risk ≠
action eligibility. A high posterior does not automatically authorize an action.

## Human escalation

Escalation is a decision output, not a failure. It carries the unresolved
proposition, the evidence summary, and the specific information needed.
