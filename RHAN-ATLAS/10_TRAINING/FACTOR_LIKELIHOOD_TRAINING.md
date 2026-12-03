# Factor Likelihood Training

**Status:** NORMATIVE · **Version:** 1.0

## Target

For proposition `P` and observation `E`:

```
max_θ Σ log p_θ(E | P, M)
```

The model outputs a full likelihood vector over the proposition state. For binary
propositions, output the log-likelihood ratio.

## Procedure

1. Build observation/proposition pairs with target provenance.
2. Hold out source sequences and calibrate on validation.
3. Fit the factor head by conditional NLL.
4. Fit temperature/vector scaling on validation (not test).
5. Evaluate NLL, Brier, ECE, and likelihood-ratio calibration.
6. Register the calibration version with the artifact.

## Prior correction

If training prevalence differs from deployment, apply the log prior ratio:

```
ℓ_corrected = ℓ_raw + log(p_deploy(H=1)/p_deploy(H=0))
              - log(p_train(H=1)/p_train(H=0))
```

Store both priors in the artifact.

## Failure conditions

- A factor with ECE above threshold is `PROVISIONAL` and cannot drive a decision.
- A factor trained on a reference model's error is invalid.
- A factor with no calibration version is `uncalibrated`.

## Verification

Synthetic ground-truth factors with known likelihoods must be recovered within
tolerance; a permuted-label control must degrade to chance.
