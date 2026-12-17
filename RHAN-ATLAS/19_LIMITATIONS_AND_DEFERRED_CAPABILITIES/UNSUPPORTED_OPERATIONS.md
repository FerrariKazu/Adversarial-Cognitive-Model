# Unsupported Operations

**Status:** NORMATIVE · **Version:** 1.0

These must return an explicit `UNSUPPORTED_*` status, never a fabricated result.

| Operation | Status |
|---|---|
| Metric 3D position/distance | `UNSUPPORTED_METRIC_GEOMETRY` |
| Moving-camera pose estimation | `UNSUPPORTED_MOVING_CAMERA` |
| General multi-camera association | `UNSUPPORTED_MULTI_CAMERA` |
| Arbitrary cross-entity continuous covariance | `UNSUPPORTED_CROSS_ENTITY_COVARIANCE` |
| Learned reliability without outcome labels | `UNSUPPORTED_RELIABILITY` |
| General dependence detection from similarity | `UNSUPPORTED_DEPENDENCE_DETECTION` |
| Complementarity recognition | `UNSUPPORTED_COMPLEMENTARITY` |
| General contradiction detection | `UNSUPPORTED_GENERAL_CONTRADICTION` |
| Near-duplicate identity | `UNSUPPORTED_NEAR_DUPLICATE_IDENTITY` |
| Causal query without identified SCM | `NOT_IDENTIFIED` |
| Counterfactual without identified noise posterior | `NOT_IDENTIFIED` |
| Autonomous safety-critical action | `UNSUPPORTED_SAFETY_CERTIFICATION` |
| Claims of superiority over mean-feature LR | `UNSUPPORTED_SUPERIORITY` (unless new evidence) |

## Behaviour

The response includes the unsupported capability, the reason, and the closest
supported alternative. It does not silently approximate and present the result as
supported.
