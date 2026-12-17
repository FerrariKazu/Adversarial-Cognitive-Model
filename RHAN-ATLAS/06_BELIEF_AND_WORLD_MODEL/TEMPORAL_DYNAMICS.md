# Temporal Dynamics

**Status:** NORMATIVE · **Version:** 1.0

## Time model

- Epochs are ordered by `capture_start_ns`; ties are broken by acquisition id.
- The lag is 30 epochs **and** ≤ 2.0 s. If either limit is reached, the lag
  advances.
- Out-of-order observations are inserted by timestamp; if an observation arrives
  after its epoch has left the lag, it triggers a replay from the checkpoint, not
  an in-place insertion.
- Duplicate timestamps with different acquisitions are allowed; ordering is
  deterministic but the dependence is unknown.

## Dynamics

- Entity motion: constant velocity with damping.
- Birth/death: Poisson birth intensity + survival probability.
- Events: start/end intervals with duration models.
- Scene relations: evolve with entity geometry; relation changes are audited.

## Temporal leakage prevention

Training/validation/test splits are by source sequence and time; no frame from a
sequence appears in two splits. Feature normalization statistics are fit on train
only. The lag never crosses a split boundary in evaluation.

## Clock discipline

All stored times are UTC ns. A monotonic clock is used for runtime budgets; wall
clock is used only for capture metadata. Clock skew is recorded; if skew exceeds
the lag cap, the affected observations are marked `TIME_UNCERTAIN`.
