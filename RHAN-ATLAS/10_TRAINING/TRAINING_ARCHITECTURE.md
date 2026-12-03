# Training Architecture

**Status:** NORMATIVE · **Version:** 1.0

## Principle

The probabilistic inference engine is not trained as a recurrent updater. Learned
components produce representations, measurements, and factor likelihoods. The
filter's mathematics is fixed; only its model parameters (process/measurement
noise, transition parameters) may be fit by likelihood.

## Stages

| # | Stage | Trainable | Objective | Depends on |
|---|---|---|---|---|
| 1 | Visual representation | backbone adapter | self-supervised / detection auxiliary | data |
| 2 | Detection & segmentation | encoder heads | `L_det` | 1 |
| 3 | Geometry & motion | box/mask variance heads | Gaussian NLL | 2 |
| 4 | Entity association | association feature head + scoring head | `L_assoc` (structured global NLL) + `L_assoc_aux` (pairwise regularizer) | 2 |
| 5 | Scene relations | relation head | `L_scene` | 2, 3 |
| 6 | Dependence estimation | joint factor head | `L_dependency` on verified joint-outcome labels; provenance certificate only as inclusion criterion | 4, joint-outcome data |
| 7 | Reliability | reliability head | `L_reliability` on train outcomes; calibration on validation; test untouched | outcomes |
| 8 | Factor likelihoods | factor heads + calibration | `L_factor` | 2–6 |
| 9 | Belief-state learning | upstream factor/transition only | `L_belief` (small exact cases) | 8 |
| 10 | World dynamics | transition/observation model | `L_world` | 8 |
| 11 | Decision learning | decision policy/thresholds | task loss | 8, 10 |
| 12 | Active sensing | sensing policy/value | `L_sense` | 10, 11 |
| 13 | Adaptive computation | compute policy/value | `L_compute` | 8, 11 |
| 14 | Causal modeling | SCM parameters | `L_causal` | identified SCM |
| 15 | Calibration | temperature/isotonic | `L_cal` | 8 |
| 16 | Continual learning | any of the above | scoped update | all |

Stages are dependency-ordered; a stage may not consume a later stage's outputs.

## Gradient ownership

- `L_det`, `L_assoc`, `L_scene`, `L_factor`, `L_dependency`, `L_reliability`
  update encoder/head parameters. `L_assoc_aux` updates only the association
  feature trunk; it never updates the scoring head, calibration, or a reported
  association metric.
- `L_world` updates the world model; it does not update the filter core.
- `L_sense`, `L_compute` update policies.
- `L_belief` may update factor and transition models through the filter's
  differentiable likelihood; it does not create a learned recurrent state.
- The filter's discrete enumeration, assignment sampling, resampling, and MH moves
  have no gradients.
- No loss updates a parameter owned by another stage without an explicit interface.

The complete ownership table is in `OBJECTIVES_AND_LOSSES.md` section 9.

## Anti-leakage

Splits by source sequence and time; no frame overlap; no test-set calibration; no
training on Stage 1C test or Stage 1D confirmatory data.
