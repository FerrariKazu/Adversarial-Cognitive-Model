# Calibration

**Status:** NORMATIVE · **Version:** 1.0

## Scope

Calibrate factor likelihoods, association scores, reliability estimates, and
decision probabilities separately. A single global temperature is not sufficient
if the heads have different semantics.

## Methods

- Temperature scaling for categorical logits.
- Vector scaling for multi-class.
- Isotonic regression for binary reliability (with monotonicity constraint).
- Dirichlet calibration only if data supports it.

## Protocol

1. Fit on validation only.
2. Evaluate on held-out: NLL, Brier, ECE (15 bins), reliability curve.
3. Report class-conditional ECE and worst-class ECE.
4. Store the calibration artifact with version and fit split.

## Rules

- Uncalibrated probabilities are labelled `uncalibrated`; they cannot be used in a
  decision loss that assumes calibrated probabilities.
- Calibration does not fix a wrong likelihood; it only adjusts scale.
- A calibration improvement is not evidence of a better mechanism.
