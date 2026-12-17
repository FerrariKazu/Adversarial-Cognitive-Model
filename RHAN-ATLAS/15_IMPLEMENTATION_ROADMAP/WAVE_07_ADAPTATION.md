# Wave 7 — Adaptive Perception

**Status:** PLANNING TARGET · **Version**: 1.0

## Deliverables

- VOI estimator (sensing) and VOC estimator (computation), separate.
- Budgeted control loop (≤3 computations, ≤2 requests).
- Policies with offline training and random/never-ask baselines.
- Audit records for every proposal and outcome.

## Files

`rhan_atlas/adaptive/{voi,voc,budget,policy,loop}.py`.

## Prerequisites

Waves 5–6; calibrated outcome model.

## Tests

Policy beats random at matched budget; budget exhaustion visible; computation
never creates an observation; VOI interval crossing zero → no request.

## Acceptance

G8: measured improvement over baselines with cost sensitivity; otherwise the fixed
audited rule is used and the learned policy is not claimed.

## Rollback

Disable learned policies; keep fixed budgets and the audit trail.
