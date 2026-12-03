# Active Policy Training

**Status:** NORMATIVE · **Version:** 1.0

## Sensing policy

Learn `π_s(a | B, budget)` to maximize expected task value minus cost/risk.

```
L_sense = -E[VOI(a) - λ_budget * 1[budget exhausted]]
```

Train offline from logged outcomes or a validated simulator. On-policy exploration
requires a safety envelope and is not allowed in the initial profile.

## Computation policy

```
L_compute = -E[VOC(c) - cost(c)]
```

Actions are the allowed refinements; the policy may not invent a refinement that
creates a new observation.

## Validation

- Off-policy evaluation with importance weights and a support check.
- A random-policy baseline at matched budget.
- A "never ask" baseline.
- Cost sensitivity analysis.

## Failure

If the learned policy does not beat random at matched budget, it is not used; the
system falls back to a fixed, audited rule.
