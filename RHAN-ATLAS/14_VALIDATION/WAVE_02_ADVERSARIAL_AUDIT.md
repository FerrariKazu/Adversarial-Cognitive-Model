# Wave 2 Adversarial Audit

**Status:** VALIDATION EVIDENCE · **Version:** 1.0 · **Date:** 2026-11-26

Scope: independent adversarial review of the production discrete inference path
(`rhan_atlas/inference/{assignment,murty,branch_bound}.py`) against the Wave 2
mathematical obligations. The packaged exact oracle was not modified.

## Method

The audit derived reference completion sets directly from the parsed structural
arrays, independently of the production solvers and the oracle. It checked:

- recursive Murty prefix partitions, including private birth/clutter slots,
  allowed masks, forced edges and forbidden edges;
- canonical top-K ordering and omitted-mass bounds through equal-mass tie groups;
- B&B completion accounting, pairwise-disjoint frontier branches, equal bounds,
  zero-mass leaves, node budgets and pruning;
- additive and joint-factor upper bounds against every completion of sampled
  partial nodes;
- log-space residual calculations at `±1000` and beyond;
- duplicate/conflicting factor identities and factor-order determinism.

## Confirmed findings and corrections

| ID | Severity | Affected implementation | Invariant violated | Minimal reproduction | G2 impact | Correction and regression evidence |
|---|---|---|---|---|---|---|
| A-01 | High | `rhan_atlas/inference/murty.py` | The retained top-K must be the canonical globally highest-mass K assignments; truncation through an equal-mass group must not depend on solver queue order. | `{"n_entities": 2, "n_detections": 2}`, all masses zero, `assignment_cap=1`. Before the fix the result was `(E0, E1)`, not the oracle's canonical first assignment `(B, B)`. | Yes: top-K ordering and downstream uniform assignment selection. | Tie-aware settling enumerates through the equal-mass boundary before retaining K; retained candidates are sorted by `(-log_weight, signature)`. `test_murty_tied_topk_is_canonical_not_solver_order` covers caps 1, 2, 3, 10 and 14. |
| A-02 | High | `rhan_atlas/inference/assignment.py` (`parse_problem`) | Every factor contribution must be applied exactly once; conflicting definitions under one `factor_id` must not be silently discarded. | Two `JointFactor` objects with `factor_id="same"` and values `1.0` and `2.0`. Before the fix only the first was kept. | Yes: silently wrong joint likelihood and result hash. | Identical repeated references are deduplicated; conflicting repeats raise `ValidationError`. Factors are sorted by `factor_id` for order-independent evaluation. `test_conflicting_duplicate_factor_ids_fail_and_identical_repeats_are_once` and `test_factor_order_is_canonical_and_evaluated_once_per_assignment`. |
| A-03 | Medium | `rhan_atlas/inference/branch_bound.py` | A pruned/closed node may not contain a completion that could enter the top-K; pruning must preserve the assignment-cap selection guarantee. | Two-detection additive problem forced through B&B, `assignment_cap=2`, `prune_mass_floor=0.9`. Before the fix a high floor closed competitors before the cap was filled, returning one retained assignment. | Yes when pruning is enabled: top-K selection could be incomplete. | Nodes are pruned only after the cap is filled and only when `U_sum` is strictly below the current K-th mass. `test_branch_and_bound_pruning_does_not_remove_topk_competitors`. |

## Bound and numerical findings

No further confirmed defect was found in the B&B additive/joint bound
construction, frontier partition, residual accounting, or log-space aggregation.
The audit added independent checks for multiple joint factors, frontier-node
bounds, equal B&B bounds, pruning, `±1000` log masses, and explicit non-finite
semantics (`test_branch_and_bound_frontier_accounting_and_residual_cover_omitted_mass`,
`test_joint_bound_dominates_every_completion_of_each_frontier_node`,
`test_branch_and_bound_equal_bounds_are_canonical_at_the_cap`,
`test_log_space_extremes_do_not_produce_nan_or_false_exactness`).

B&B additionally uses strict comparison at the equal-bound settlement boundary,
so an equal-mass frontier branch is expanded before the top-K set is closed.

## Verification after correction

- Full Wave 0–2 focused regression: `164/164 passed` (126 prior + 38 Wave 2,
  including 10 new adversarial tests).
- `murty_oracle_check.py`: 60 problems, tolerance `1e-10`.
- `bb_residual_check.py`: 60 exhaustive + 48 bounded, tolerance `1e-10`.
- Schema harness: 11 schemas, 22 fixtures, all META/REF/POS/NEG checks.
- Manifest: updated and verified after documentation changes.

## Follow-up zero-mass audit

A separate narrowly scoped review resolved the structural-versus-posterior
ambiguity and corrected B&B short-filling when positive support was below K. See
`WAVE_02_ZERO_MASS_AUDIT.md` and `tests/test_rhan_atlas_wave2_zero_mass.py`.

## Audit limits

The independent completion enumerator covers the supported small structural
space and intentionally does not replace the oracle for large random problems.
The audit does not establish particle-filter, importance-weighting, UKF, or
later-wave correctness. Zero-mass B&B leaves may be represented by closed nodes
instead of retained assignments when the structural cap exceeds the retained
finite-mass support; their residual mass bound is still exact zero.
