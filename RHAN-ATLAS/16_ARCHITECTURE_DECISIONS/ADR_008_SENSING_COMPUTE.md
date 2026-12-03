# ADR-008 — Separate Sensing and Computation Budgets

**Status:** Accepted

## Context

Re-processing an existing image can improve a decision but does not create new
evidence. Conflating it with a new observation would double-count.

## Decision

Sensing actions create a new `ObservationRecord`/`acquisition_id`; computation
actions create a replacement factor with a `supersedes` link and
`creates_new_observation=false`. Separate budgets: ≤3 computations/epoch, ≤2
requests/episode.

## Consequences

- VOI and VOC have separate value functions and audits.
- A refinement cannot increase the independent witness count.
- Budget exhaustion is visible in the decision.

## Rejected alternatives

One shared budget (hides the distinction); unlimited refinement (unbounded compute,
false evidence).
