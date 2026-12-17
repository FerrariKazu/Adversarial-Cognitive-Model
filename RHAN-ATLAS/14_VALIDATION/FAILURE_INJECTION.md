# Failure Injection

**Status:** NORMATIVE · **Version:** 1.0

| ID | Injection | Expected |
|---|---|---|
| F-01 | Corrupt checkpoint hash | `CHECKPOINT_CORRUPT`; parent used; no silent truncation |
| F-02 | NaN in log weight | `NUMERICAL`; epoch fails; belief unchanged |
| F-03 | Singular covariance | jitter logged; retry once; else `NUMERICAL` |
| F-04 | Assignment cap hit | `INCOMPLETE/ASSIGNMENT_TAIL` with bound |
| F-05 | Non-additive factor no bound | `INCOMPLETE/NO_ADMISSIBLE_BOUND` |
| F-06 | Budget exceeded | stop; `BUDGET`; decision reports it |
| F-07 | Missing provenance | fallback; `dependence_unknown`; no fake id |
| F-08 | Schema major mismatch | reject; no state change |
| F-09 | Partial write | discarded; previous valid checkpoint intact |
| F-10 | Duplicate factor id | second application refused; audit warning |
| F-11 | Clock skew | `TIME_UNCERTAIN`; lag decision recorded |
| F-12 | GPU OOM | `BudgetExceeded`; no silent CPU fallback |
| F-13 | Empty observation set | no-op epoch; status COMPLETE with zero factors |
| F-14 | All particles -inf | `PARTICLE_DEPLETION`; retry only if configured |

## Requirement

Every injected failure must leave a valid audit entry and must not produce a
higher-confidence output than the non-failed path. Tests assert both.
