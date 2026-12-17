# Verification Strategy

**Status:** NORMATIVE · **Version:** 1.0

## Layers

1. **Mathematical core** (NumPy only): exact oracle, unit tests, property tests.
2. **Contract layer**: schema validation, round-trip, version compatibility.
3. **Pipeline layer**: synthetic end-to-end from observations to decisions.
4. **Perception layer**: encoder metrics on held-out sequences.
5. **System layer**: replay, audit chain, budgets, failure injection.

## Independence rule

The exact oracle must not import the optimized enumerator, filter, or UKF. It is a
separate implementation with its own tests. Agreement is evidence of correctness,
not proof of model validity.

## Test record

Every test has an id, requirement, setup, procedure, expected result, metric,
threshold, and failure interpretation. A passing unit test does not establish
probabilistic correctness.

## Proposed vs achieved

All thresholds in `ACCEPTANCE_MATRIX.md` are **VALIDATION TARGETS**. None is
achieved by this blueprint. Stage 1C/1D results are historical and not upgraded.
