# Uncertainty Propagation

**Status:** NORMATIVE · **Version:** 1.0

## Types (kept separate)

| Type | Source | Representation |
|---|---|---|
| State uncertainty | particle spread + UKF covariance | `P_e`, particle weights |
| Existence uncertainty | ξ marginals | probability |
| Identity uncertainty | discrete assignment modes | posterior over hypotheses |
| Model uncertainty | ensemble/calibration | `model_uncertainty` |
| Measurement uncertainty | encoder heads | `R`, logvar |
| Dependence uncertainty | unknown R | sensitivity band |
| Calibration uncertainty | calibration version | interval / `uncalibrated` |
| Inference uncertainty | truncation/MC/budget | status fields |

## Propagation

- UKF covariance propagates through `F,Q` and updates through `H,R`.
- Particle weights carry discrete uncertainty.
- Categorical posteriors update with full likelihood vectors.
- A reported predictive interval combines state and measurement uncertainty only
  when their independence is justified; otherwise the dependence is stated.
- Unknown dependence adds a band, not a single number.

## Reporting contract

Every reported probability or interval carries:
`{value, type, calibration_version|null, belief_version, inference_status,
limitations[]}`. A bare float in a decision record is a schema violation.

## Prohibited

- Softmax entropy labeled "uncertainty" without calibration.
- A single scalar "confidence" mixing state, model, and dependence uncertainty.
- Dropping the between-particle covariance from a reported interval.
