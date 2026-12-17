# Wave 2 Traceability Map

**Status:** IMPLEMENTATION EVIDENCE · **Version:** 1.2 · **Date:** 2026-11-26

Wave 2 implements production discrete assignment enumeration only. Particle
filtering, importance weighting, FL-RBPF, UKF, smoothing, perception, training,
and active perception remain out of scope.

| Capability | Mathematical specification | Runtime implementation | Acceptance evidence |
|---|---|---|---|
| Detection-to-choice assignment space and `N_max` | `ASSOCIATION_ENUMERATION.md` §Assignment space; `MURTY_ASSIGNMENT.md` §1–3 | `rhan_atlas/inference/assignment.py`: `Assignment`, `AssignmentProblem`, `count_formula`, `count_possible` | `tests/test_rhan_atlas_wave2_assignment.py::test_count_formula_matches_bruteforce_all_oracle_limits` |
| Square `R=N+2M` matrix, dummy rows, private birth/clutter slots | `MURTY_ASSIGNMENT.md` §2–3 | `build_matrix`, `solve_hungarian`, `project_permutation` | `test_canonical_square_matrix_dimensions_and_private_slots`; `test_hungarian_and_projection_worked_m2_n1` |
| Additive k-best enumeration | `MURTY_ASSIGNMENT.md` §6; ADR-003 | `rhan_atlas/inference/murty.py` | `test_murty_worked_example_matches_every_oracle_assignment`; randomized oracle agreement |
| Non-additive best-first enumeration | `BRANCH_AND_BOUND.md` §4–5; ADR-003 | `rhan_atlas/inference/branch_bound.py` | `test_branch_and_bound_matches_oracle_on_exhaustive_small_nonadditive_cases` |
| Murty recursive prefix partition | `MURTY_ASSIGNMENT.md` §6; `ASSOCIATION_ENUMERATION.md` §Partition | `murty._partition`, `solve_compact` | `test_murty_prefix_partition_is_recursively_disjoint_and_complete`; `test_murty_child_contract_fixes_prefix_and_forbids_designated_edge` |
| Canonical equal-mass top-K settling | `MURTY_ASSIGNMENT.md` §6–7 | tie-aware `enumerate_murty` loop | `test_murty_tied_topk_is_canonical_not_solver_order`; `test_branch_and_bound_equal_bounds_are_canonical_at_the_cap` |
| Structural zero-mass top-K | `ASSOCIATION_ENUMERATION.md` v1.2 zero-mass contract; `MURTY_ASSIGNMENT.md` §7 | tie-aware Murty; post-cap B&B zero-branch guard | `tests/test_rhan_atlas_wave2_zero_mass.py` (7 tests) |
| Structural vs posterior completeness | `ASSOCIATION_ENUMERATION.md` v1.2; `BRANCH_AND_BOUND.md` §6 | `exhaustive`, `complete`, `structural_enumeration_complete`, `posterior_mass_complete`, zero/positive retained counts | `test_to_dict_exposes_structural_and_posterior_completeness_separately`; zero-mass tests |
| Factor identity and order integrity | `JOINT_PROBABILITY_MODEL.md`; `IMPORTANCE_WEIGHTING.md` §3 | `parse_problem`, `_same_joint_factor`, `evaluate_factors` | `test_conflicting_duplicate_factor_ids_fail_and_identical_repeats_are_once`; `test_factor_order_is_canonical_and_evaluated_once_per_assignment` |
| B&B pruning preserves top-K | `BRANCH_AND_BOUND.md` §5 | post-cap strict `U_sum` pruning guard | `test_branch_and_bound_pruning_does_not_remove_topk_competitors` |
| Disjoint Murty/B&B dispatch | `ASSOCIATION_ENUMERATION.md` §Partition; ADR-003 | `rhan_atlas/inference/dispatch.py`: `select_method`, `enumerate_assignments` | `test_dispatch_is_disjoint_and_conservative` |
| Factor application exactly once | `JOINT_PROBABILITY_MODEL.md`; `IMPORTANCE_WEIGHTING.md` §3 | `evaluate_factors`, `assignment_context`, `JointFactor` | `test_joint_factor_is_evaluated_exactly_once_per_retained_leaf`; constant-factor test |
| Murty truncation mass bound | `MURTY_ASSIGNMENT.md` §7 | `enumerate_murty` residual branch | `test_murty_topk_and_residual_bound_cover_exact_omitted_mass` |
| B&B admissible mass and disjoint frontier | `BRANCH_AND_BOUND.md` §4–6 | `_node_bounds`, `_make_node`, frontier accounting | `test_branch_and_bound_topk_and_residual_bound_cover_exact_omitted_mass`; `bb_residual_check.py` |
| No fake bound / no false exact posterior | `APPROXIMATION_AND_FAILURE_SEMANTICS.md`; `BRANCH_AND_BOUND.md` §7 | `NO_ADMISSIBLE_BOUND`, `BUDGET`, `posterior_status` | `test_missing_joint_bound_fails_closed_without_numeric_fallback`; `test_declared_bound_below_actual_factor_fails_closed`; incomplete-posterior test |
| Distinct resource counters | `ASSOCIATION_ENUMERATION.md` §Enumeration contract; ADR-011 | `EnumerationResult`: `n_assignments_possible`, `assignment_cap`, `assignments_evaluated`, `assignments_retained`, `search_nodes_expanded`, `frontier_nodes`, `residual_mass_bound` | resource and budget tests; `verify_particle_budgets.py` remains unchanged |
| Independent oracle comparison | `EXACT_ENUMERATION_ORACLE.md` | `rhan_atlas/verification/oracle.py` unchanged; production modules do not import it | `murty_oracle_check.py`: 60 problems; `bb_residual_check.py`: 60 exhaustive + 48 bounded |

## Oracle comparison tolerances

- Assignment log weights and partition function: absolute/relative `1e-10`.
- Normalized assignment and marginal probabilities: `1e-9`.
- Residual bound validity: numerical slack `1e-9` against exact omitted mass.
- The oracle executable and production solvers share no assignment algorithm.

## Explicit limits

- Production assignment is implemented for one active entity set. Existence
  vector enumeration is rejected with `UnsupportedCapability`; fixed existence
  and its prior contribution are implemented.
- Joint factors must expose a finite `max_log_mass` or `upper_bound` for residual
  certification. A callable without either produces `NO_ADMISSIBLE_BOUND`.
- A non-constant additive joint factor is not silently folded into the Murty
  matrix; it requires B&B and a declared bound.
- No `p_D` or empirical missed-detection probability is introduced. The
  structural zero missed-detection baseline remains unchanged.
- No particle weights, ESS, resampling, MH, UKF, smoothing, or perception are
  implemented in this wave.

## Gate

G2 is claimed only for the discrete-assignment criteria: Murty/additive oracle
agreement, B&B/non-additive oracle agreement, correct disjoint partitioning,
canonical equal-mass top-K ordering, exact-once factor accounting,
marginal/partition agreement, and valid residual upper bounds on exhaustive small
cases. The claim is post-audit: see `WAVE_02_ADVERSARIAL_AUDIT.md` for A-01–A-03
and `WAVE_02_ZERO_MASS_AUDIT.md` for the structural/posterior zero-mass
contract. G3, G4, and G5–G9 remain `NOT RUN`.
