# Metric scale from reference objects (step 8)

Scale is estimated from objects of known size. A single reference is always accepted (its uncertainty may be missing). Multiple references are combined with inverse-variance weights (weight = 1 / uncertainty**2); the reported uncertainty is `sqrt(1 / sum(1 / uncertainty**2))`.

The estimator abstains when:
- there is no reference object, or a reference factor is non-finite;
- any reference size (known or measured) is non-positive or non-finite (implausible size); no magnitude limit is applied;
- two or more references have a missing, zero, negative or non-finite uncertainty (inverse-variance weights are undefined);
- two or more references disagree beyond the agreement tolerance.

Synthetic tests with exact ground truth report error on accepted cases, error on all cases, and coverage.
