# Predictive World Model

**Status:** NORMATIVE · **Version:** 1.0

## Transition

```
p_θ(S_{t+1} | S_t, a_t, C_t)
```

`C_t` is the context (task, scene, known events). The transition factorizes over
entities conditional on the discrete set, with shared scene context:

```
p(S_{t+1}|S_t) = p(births/deaths) ∏_e p(x_{e,t+1}|x_{e,t}, a_t)
                 ∏_e p(c_{e,t+1}|c_{e,t}, context)
                 × p(Q_{t+1}|Q_t, events)
```

## Observation prediction

```
p_θ(O_t | S_t, V_t, Q_t, C_t)
```

`V_t` is visibility, `Q_t` observation quality. The model predicts measurements
(detection, box, category, visibility), not raw pixels, in the initial profile.

## Requirements

- Predictions are labeled `predicted=true` and never enter the observation store.
- An unexpected observation updates the belief through factors; it is not written
  back as a transition.
- Prediction horizons are explicit; beyond the validated horizon the output is
  `EXTRAPOLATION` with increased uncertainty.
- Predictive uncertainty includes process noise and parameter uncertainty; it is
  not the same as the filtering posterior.

## Validation

Held-out sequence likelihood, calibration of predicted intervals, and a
prediction-vs-observation separation test. Until validated, the world model is
`PROVISIONAL` and cannot drive a safety action.
