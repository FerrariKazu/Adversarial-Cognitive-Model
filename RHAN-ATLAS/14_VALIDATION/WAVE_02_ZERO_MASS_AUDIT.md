# Wave 2 Zero-Mass Assignment Audit

**Status:** VALIDATION EVIDENCE · **Version:** 1.0 · **Date:** 2026-11-26

Scope: the structural-versus-posterior meaning of zero-mass assignments in the
Wave 2 discrete enumerators. The exact-enumeration oracle was not modified.

## Specification ambiguity and resolution

The prior normative text did not explicitly say whether zero-mass (`-inf`)
structural assignments count toward `K` and `K_actual`. Two readings are possible:

1. K structurally feasible assignments ordered by weight, including `-inf`; or
2. K assignments with positive posterior support.

The existing canonical evidence supports reading 1:

- `N_max` is the structural projection count, independent of edge mass.
- `MURTY_ASSIGNMENT.md` §9 requires the first K Murty projections to agree with
  the exact oracle's sorted assignments, and the oracle enumerates `-inf`
  projections.
- The residual bound is expressed as `(N_max - K) Ω_{K+1}`, which can be exactly
  zero when `Ω_{K+1}=-inf` while structural assignments remain.

This audit therefore establishes the following **versioned operational contract**
(recorded in `ASSOCIATION_ENUMERATION.md` v1.2). It is not presented as a recovered
statement from a missing original source.

| Term | Contract |
|---|---|
| Structurally feasible | Valid projection in the `N_max` space; includes zero-mass assignments. |
| Positive posterior support | Assignment with finite `log_weight`. |
| Retained positive-mass hypotheses | Enumerated structural assignments with finite mass, up to the cap. |
| Zero-mass assignment | Structurally feasible assignment with `log_weight=-inf`. |
| Exhaustive structural enumeration | Every structurally feasible assignment was enumerated/retained; `exhaustive=true`. |
| Posterior-mass completeness | Omitted posterior mass is certified within tolerance; `complete=true`. It does not imply structural completeness. |
| Top-K | First K structural assignments by descending log weight and canonical signature, including zero-mass assignments. |

`posterior_status` is `EXACT` only when structural enumeration and posterior-mass
completion both hold; `CERTIFIED_TAIL` when posterior mass is certified but zero
branches may be omitted or a structural cap remains; `INCOMPLETE` otherwise.

## Findings

| ID | Severity | Finding | Minimal reproduction | Correction and evidence |
|---|---|---|---|---|
| Z-01 | Medium | B&B could return fewer than K structural hypotheses when positive support was below K and zero-mass alternatives remained, because zero branches were closed before the cap filled. | `n_entities=0`, `n_detections=2`, birth masses `[0,0]`, clutter `[-inf,-inf]`, `assignment_cap=2`. Old B&B returned only the single positive assignment; the structural top-2 includes the canonical first zero-mass alternative. | B&B now expands zero branches until K is filled by strictly positive mass; only then may a zero branch be closed. `tests/test_rhan_atlas_wave2_zero_mass.py` covers caps 1, 2, and 4 and compares both Murty and B&B with the oracle. |
| Z-02 | Low | The result contract exposed `exhaustive` and `complete` without explicitly naming the structural-versus-posterior distinction; a zero residual could be misread as structural completeness. | A cap that retains exactly the positive support while zero structural assignments remain has `exhaustive=false`, `complete=true`, `tail_bound=0`, and no exact partition. | Added `structural_enumeration_complete`, `posterior_mass_complete`, positive/zero retained counts to `EnumerationResult` and `to_dict`, and documented the contract. `test_to_dict_exposes_structural_and_posterior_completeness_separately`. |

## Edge-case coverage

`tests/test_rhan_atlas_wave2_zero_mass.py` covers:

- fewer than K positive-mass assignments, with zero-mass structural fill;
- more than K positive-mass assignments;
- zero-mass structural assignments after positive-mass hypotheses;
- equal zero-mass alternatives and canonical ordering;
- entirely impossible assignment spaces, both structurally exhaustive and
  structurally capped;
- zero-mass frontier representation;
- assignment caps reached while zero-mass structural assignments remain;
- all-impossible results returning no MAP and no normalized posterior.

A separately constructed B&B tree with an admissible joint bound equal to the
positive mass exercises both paths: zero-mass children closed after K is filled,
and a remaining zero-mass leaf on the frontier. The residual remains exactly
zero and neither category contributes mass.

## Verification

- Zero-mass suite: `7/7 passed`.
- Full Wave 0–2 regression with audits: `171/171 passed`.
- `murty_oracle_check.py`: 60 problems, `1e-10`.
- `bb_residual_check.py`: 60 exhaustive + 48 bounded, `1e-10`.
- Schema and manifest checks remain separate acceptance evidence.

## Limits

The audit covers the supported small structural space and does not establish
particle-filter, importance-weighting, UKF, or later-wave correctness. The
structural top-K contract means a zero-mass structural assignment can be sampled
if K reaches it; this is consistent with the canonical enumeration contract but
is not a claim of positive posterior support. Downstream proposal policies remain
outside this Wave 2 scope.
