# Causal Validation

**Status:** NORMATIVE · **Version:** 1.0

## Required evidence by claim

| Claim | Minimum evidence |
|---|---|
| Association | held-out predictive likelihood |
| Intervention effect | randomized/controlled intervention or justified natural experiment |
| Counterfactual | identified SCM + validated abduction + sensitivity analysis |
| Mechanism | ablation/intervention separating competing mechanisms |

## Tests

- **Graph consistency:** implied conditional independences vs data.
- **Intervention recovery:** simulate a known SCM, apply `do`, compare.
- **Placebo intervention:** an irrelevant intervention must show no effect.
- **Sensitivity:** unmeasured confounding band; report if the sign flips.
- **Scope:** out-of-scope query must return `NOT_IDENTIFIED`.

## Prohibitions

- Equating predictive accuracy with causal validity.
- Reporting a point effect when only bounds are identified.
- Using an LLM's narrative as causal evidence.
- Hiding a failed placebo test.
