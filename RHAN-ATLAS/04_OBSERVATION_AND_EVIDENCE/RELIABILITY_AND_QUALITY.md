# Reliability and Quality

**Status:** NORMATIVE · **Version:** 1.0

## Three distinct variables

| Variable | Definition | Source |
|---|---|---|
| Quality | image/sensor degradation (blur, noise, exposure, resolution) | measurable from the observation |
| Reliability | probability the factor's likelihood is trustworthy for this proposition | valid outcomes or controlled supervision |
| Informativeness | expected information gain about the proposition | model + current posterior |

A clear image may be uninformative. A degraded image may still be useful. None of
the three is the encoder softmax confidence.

## Reliability estimate

```
r_g = σ( f_θ(quality, proposition, source_group, calibration_features) )
```

`f_θ` is trained only on labels derived from valid outcomes (e.g. held-out
correctness with a proper scoring rule) or controlled perturbations with known
ground truth. Reference-model mistakes are **not** labels.

## Use

- `r_g` may scale a factor only through a calibrated likelihood model; it may not
  be used as a post-hoc multiplier without validation.
- Uncalibrated reliability ⇒ `reliability=unknown` and the factor enters the
  sensitivity band.
- Reliability estimates are versioned; a decision records the version used.

## Validation

Required: reliability calibration curve, AUROC for error detection, and realized
vs predicted information correlation. Until all three pass on untouched data, the
claim is `PROVISIONAL`, not "learned reliability".
