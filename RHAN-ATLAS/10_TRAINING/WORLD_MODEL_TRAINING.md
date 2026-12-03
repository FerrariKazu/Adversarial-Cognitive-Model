# World Model Training

**Status:** NORMATIVE · **Version:** 1.0

## Objective

```
L_world = -Σ_t log p_θ(O_t | S_t) - Σ_t log p_θ(S_t | S_{t-1})
```

The first term trains the observation model; the second the transition. In
practice, use teacher-forced one-step likelihood plus multi-step rollout with
scheduled sampling.

## Targets

- Future frame measurements (detection/box/category/visibility), not raw pixels.
- Sequence-disjoint and time-disjoint splits.
- Predicted states are never treated as observations during training.

## Metrics

One-step NLL, multi-step NLL, calibration of predicted intervals, and a
prediction/observation separation check.

## Failure

If multi-step rollout is worse than a constant-velocity baseline, the learned
dynamics are `PROVISIONAL` and the baseline is used. No claim of "world model"
beyond the validated horizon.
