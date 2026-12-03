# Objectives and Losses

**Status:** NORMATIVE · **Version:** 1.1

## 1. Primary association objective

`L_assoc` is the **structured global assignment negative log-likelihood**, not a
pairwise classifier:

```
p_θ(a | O, T) = exp(s_θ(a)) / Σ_{a'∈A(T)} exp(s_θ(a'))
L_assoc = - (1/|B|) Σ_{b∈B} log p_θ(a*_b | O_b, T_b)
```

- `a*_b` is the supervised global assignment (entity/birth/clutter for every
  detection), not a set of independent pair labels.
- `A(T_b)` is the valid assignment space for the particle's active entity set.
- For training problems larger than `assignment_cap`, the denominator uses the
  enumerated set and carries the assignment-tail bound; a truncated denominator
  must be logged and may not be presented as exact.
- The loss owns the association feature head and the assignment scoring function.

## 2. Pairwise auxiliary objective

Pairwise BCE may remain only as an auxiliary representation regularizer:

```
L_assoc_aux = λ_pair · BCE(pair_labels, pair_scores)
```

Rules:

- `λ_pair=0.1` (PROVISIONAL), selected on validation before test.
- It updates only the association feature trunk; it does not define the assignment
  posterior, the calibration map, or any reported association metric.
- It is not used for model selection on the confirmatory test set.
- Ablation must report `L_assoc` with and without the auxiliary term; the primary
  claim uses the structured NLL only.
- It may not be used to reconstruct a global assignment by thresholding pairs.

## 3. Loss table

| Loss | Definition | Target | Gradient owner |
|---|---|---|---|
| `L_det` | focal objectness + Gaussian box NLL + mask BCE/Dice | annotations | encoder heads |
| `L_assoc` | structured global assignment NLL | identity annotations | association head |
| `L_assoc_aux` | pairwise BCE regularizer, `λ_pair=0.1` | identity annotations | association feature trunk only |
| `L_scene` | cross-entropy over relation classes | relation annotations | relation head |
| `L_dependency` | joint conditional NLL on verified joint-outcome labels | joint outcome labels + valid certificate as inclusion criterion | joint factor head |
| `L_reliability` | log loss of outcome-derived correctness on train | train outcomes | reliability head |
| `L_factor` | `-Σ log φ_g(y_g | x)` with calibration | proposition labels | factor heads |
| `L_belief` | KL/NLL to exact posterior on small enumerated problems | exact oracle | factor/transition models only |
| `L_world` | sequence NLL of predicted measurements | future frames | world model |
| `L_sense` | negative expected VOI / policy value regression | simulated outcomes | sensing policy |
| `L_compute` | negative expected VOC / value regression | refinement outcomes | compute policy |
| `L_causal` | SCM likelihood + intervention prediction error | identified SCM data | SCM parameters |
| `L_cal` | temperature/vector scaling | validation outcomes | calibration parameters only |

## 4. Dependency supervision is not provenance

A provenance certificate says which observations share an acquisition or source.
It is **not** a statistical-dependence ground-truth label. `L_dependency` requires:

1. a verified joint-outcome label or a controlled joint perturbation with known
   dependence;
2. a valid certificate used only as an inclusion criterion / sampling weight;
3. the predictive model and the mechanism claim recorded separately.

If only provenance certificates are available, `L_dependency` is **not trainable**
for a mechanism claim. The system uses the unknown-dependence sensitivity set in
`04_OBSERVATION_AND_EVIDENCE/DEPENDENCE_MODEL.md`; it does not train a detector to
imitate provenance.

## 5. Reliability supervision split

| Phase | Data | Allowed operations | Forbidden |
|---|---|---|---|
| Fit | train sequences | fit reliability head, early stopping on train | calibration on test; outcome leakage |
| Calibrate | validation sequences | temperature/isotonic calibration, threshold selection | test labels; re-fitting the head |
| Evaluate | held-out test sequences | one final evaluation | calibration, threshold tuning, early stopping, model selection |

Reliability labels are outcome-derived (held-out correctness, controlled
perturbation). Reference-model mistakes are not labels. The test split is opened
once, after the calibration artifact is frozen and hashed.

## 6. Explicit non-objectives

- No independent complementarity loss.
- No universal evidence-weight loss.
- No loss that rewards confidence without calibration.
- No belief loss on problems without an exact reference.
- No pairwise-BCE-only association objective.
- No dependence loss trained on provenance certificates as if they were ground
  truth.

## 7. Calibration

`L_cal` (temperature/vector scaling) is fit on validation only, after factor
training. It is stored in the model artifact and referenced by factor records. The
calibration artifact is frozen before the test split is opened. A calibration
change is a model version change.

## 8. Weighting

Multi-task weights are selected on validation with a recorded protocol. A weight
change is a model version change. Stage 1C/1D results may not be reused to tune
weights on their test data.

## 9. Parameter ownership

| Parameter group | Losses that may update it | Stop-gradient boundary |
|---|---|---|
| Visual backbone | `L_det`, `L_assoc`, `L_scene`, `L_factor` (via heads) | filter discrete state; no gradient through enumeration |
| Association feature trunk | `L_assoc`, `L_assoc_aux` | assignment sampling; no gradient through sampled assignment |
| Association scoring head | `L_assoc` only | auxiliary BCE does not update it |
| Factor heads | `L_factor`, `L_dependency` | no gradient into filter weights |
| Reliability head | `L_reliability` | outcome labels only; no factor likelihood gradient |
| World model | `L_world`, `L_belief` via likelihood | no filter state update |
| Transition parameters | `L_belief`, `L_world` | no discrete assignment gradient |
| Sensing policy | `L_sense` | no observation likelihood gradient |
| Computation policy | `L_compute` | no evidence-factor gradient |
| SCM parameters | `L_causal` | no predictive world-model gradient |
| Calibration parameters | `L_cal` | no backbone/head gradient |

The discrete enumeration, resampling, and MH moves have no gradients. `L_belief`
may update factor and transition models through the differentiable likelihood; it
does not create a learned recurrent state or update the filter's discrete
posterior directly.
