# Approximation and Failure Semantics

**Status:** NORMATIVE · **Version:** 1.1

## Error sources (separate, never summed into one "confidence")

| Source | Bound/behaviour | Reporting |
|---|---|---|
| Assignment truncation | `ε_tail ≤ R_ub/(Z_enum+R_ub)` | `assignment_tail_bound` |
| Particle Monte Carlo | `O(1/sqrt(N_eff))`, no finite guarantee | `ess`, `n_particles` |
| UKF linearization | no general bound | `NUMERICAL` / consistency tests |
| Per-entity Gaussian factorization | cannot represent cross-entity covariance | `UNSUPPORTED_CROSS_ENTITY_COVARIANCE` |
| Unknown dependence | posterior range over the sensitivity model set; independence is one candidate | `dependence_unknown=true`, `dependence_sensitivity` |
| Uncalibrated factor | sensitivity band; `PROVISIONAL` | `calibration_version=null` |
| Missing provenance | explicit `null`/`unknown`; no fabricated group or frame-mean aggregation | `provenance_group=null`, `trusted_provenance=false` |
| Budget exhaustion | stop; do not fabricate | `INCOMPLETE/BUDGET` |

## Failure states

| State | Trigger | Behaviour |
|---|---|---|
| `ASSIGNMENT_TAIL` | cap reached, mass bound > tolerance, or next bound unavailable | Return best set, mark incomplete, bound null if unavailable |
| `NO_ADMISSIBLE_BOUND` | non-additive factor without a finite mass upper bound | Exclude from B&B, mark incomplete |
| `PARTICLE_DEPLETION` | `ESS <= 1+1e-9` or all weights `-inf`; a value `ESS < 1` is numerical, not depletion | Fail epoch; optional audited retry |
| `LOW_DIVERSITY` | unique discrete histories / N < 0.05 | Warning flag; decision must abstain or report limitation |
| `NUMERICAL` | Cholesky/QR/condition failure, `ESS` outside `[1,N]` | Leave state unchanged; fail update |
| `BUDGET` | assignment/search/computation/sensing budget exhausted | Stop; expose budget state |
| `CHECKPOINT_CORRUPT` | hash/version mismatch | Refuse restore; use parent |
| `SCHEMA_MISMATCH` | incompatible major version | Reject record |
| `TIME_UNCERTAIN` | non-monotone or excessive timestamp gap | Flag lag/transition uncertainty |
| `DEPENDENCE_SENSITIVE` | decision changes across the sensitivity set | Abstain or report the range; no single authoritative posterior |
| `UNSUPPORTED_*` | metric 3D, multi-camera, cross-entity covariance | Explicit limitation output |

## Decision coupling

A decision made under `INCOMPLETE`, `PARTICLE_DEPLETION`, `LOW_DIVERSITY`, unknown
dependence, uncalibrated factors, or `DEPENDENCE_SENSITIVE` must either abstain or
include the limitation in its output. No downstream component may upgrade the
status. The independent dependence candidate is never silently promoted to the
authoritative posterior.
