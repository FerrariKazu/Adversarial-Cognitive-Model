# Continual Learning

**Status:** NORMATIVE (contract) / PROVISIONAL · **Version:** 1.0

## Allowed updates

- Calibration maps, reliability models, factor heads, world-model parameters,
  decision thresholds, active policies.
- Each update is versioned and scoped.

## Prohibited

- Updating the FL-RBPF mathematics from a single episode.
- Re-entering old observations as new independent witnesses.
- Training on the confirmatory test set.
- Silently replacing a calibrated artifact.

## Process

1. Collect outcomes with valid provenance.
2. Freeze a regression suite (including negative cases).
3. Train the update on a train split; select on validation.
4. Evaluate on held-out; check calibration and forgetting.
5. Register the artifact; keep the previous version for rollback.
6. Audit the change.

## Drift

Monitor input distribution, calibration error, conflict rate, and abstention rate.
A drift alarm triggers revalidation, not automatic retraining.
