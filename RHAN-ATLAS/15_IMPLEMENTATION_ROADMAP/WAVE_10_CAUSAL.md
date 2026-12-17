# Wave 10 — Causal Reasoning

**Status:** DEFERRED · **Version:** 1.0

## Deliverables

- Structural Model Registry.
- `do` intervention engine.
- Counterfactual abduction–action–prediction.
- Causal validation suite (placebo, sensitivity, scope).

## Prerequisites

Wave 5; memory outcomes; identified SCMs.

## Tests

Intervention recovery on simulated SCM; placebo null; out-of-scope →
`NOT_IDENTIFIED`; confounding sensitivity.

## Acceptance

G9: only identified effects are reported as point estimates; otherwise bounds or
`NOT_IDENTIFIED`.

## Rollback

Disable causal queries; predictive outputs remain.
