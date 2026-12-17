# Wave 6 — Temporal World Model

**Status:** PLANNING TARGET · **Version:** 1.0

## Deliverables

- Transition model (entity motion, birth/death, relation evolution).
- Observation model for measurements.
- Event model with hypotheses.
- Multi-step prediction and uncertainty.
- Revision on unexpected observation.

## Files

`rhan_atlas/world/{transition,observation,events,rollout}.py`.

## Prerequisites

Wave 5; fixed-lag belief stable.

## Tests

World-model NLL vs constant-velocity; interval coverage; prediction/observation
separation; revision test.

## Acceptance

World-model gate: beats constant-velocity on held-out multi-step NLL with
calibrated intervals; predictive state never enters the observation store.

## Rollback

Use constant-velocity and disable event claims; keep the interface.
