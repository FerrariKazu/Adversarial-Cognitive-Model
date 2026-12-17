# P2 — Full-Lag MH: Implementation Specification

**Status:** Specification only; no production changes. G4 remains FAIL.

## 1. Objective
Enable full-lag MH rejuvenation (`use_full_lag = True`) only after the target density and state mutations below are implemented and tested.

## 2. Complete target density (per retained chain)
For a retained chain of epochs e=0..L-1, with states x_e, assignments a_e, observations z_e:

```
log π(a_0..a_{L-1}, x_0..x_{L-1}) =
  sum_e [ log p(a_e | x_{e-1}, existence_{e-1})   # assignment prior + births/deaths
        + log p(z_e | a_e, x_e)                    # detector + geometry/clutter
        + log p(x_e | x_{e-1}, a_{e-1})            # UKF transition/innovation
        + log p(existence_e | existence_{e-1}, a_{e-1})  # survival/death transitions
        + log factor_marginal_e(a_e, x_e) ]         # proposition factors
  - sum_e log q? (proposal terms handled by MH ratio)
```

Every term currently in `_evaluate_one_assignment` (assignment prior, detector, geometry/clutter, existence/miss) must be included; additionally:

- **Death transitions:** for each entity present at epoch e-1 but absent (died) at epoch e, add `log p(death | state, context)`; for survivors, `log p(survival)`.
- **Proposition factors:** apply `_apply_assignment`-equivalent factor update per epoch and include the resulting factor log-marginal.
- **State propagation:** UKF predict between epochs using the same `q_pos, q_vel, half_life_s` as production; birth states initialized from `birth_prior_mean/sqrt_cov` when provided.

## 3. Required state mutations
A state-consistent birth proposal must modify:
1. Discrete assignments for all affected epochs.
2. Entity existence maps (births add, deaths remove).
3. Continuous UKF states (new births get updated state; survivors predicted+updated).
4. Categorical states (births get `categorical_prior`; deaths removed).
5. Historical state records (`discrete_history`, `ancestry`, `lag_records`).
6. Proposal probabilities `q_forward`, `q_reverse` via `proposal_distribution`.
7. Forward and reverse move probabilities (reassignment vs swap mix).
8. Death-transition terms in the target.
9. Proposition-factor terms in the target.

## 4. MH correctness requirements
- Moves: reassignment of a detection to a different entity/birth/clutter; swap of two detection assignments.
- Detailed balance: `α = min(1, π(y)/π(x) * q(x|y)/q(y|x))`.
- `_apply_move` must produce a candidate whose entity existence and states are consistent; reject (target = -inf) if an assigned entity is not present in propagated state.
- Cache target evaluations by `LagState.key`; invalidate on any state mutation.

## 5. Implementation steps (isolated first)
1. Add death-transition and factor terms to a copy of `_evaluate_one_assignment` in `scratch/`.
2. Implement a complete `_lag_target_full` in scratch that propagates states, applies deaths/factors, and returns -inf on inconsistency.
3. Test detailed balance on a small finite-state model (≤4 entities, ≤2 detections, 2 epochs) by comparing empirical transition frequencies to target ratios.
4. Benchmark runtime; only enable in production if within budget and tests pass.

## 6. Current gaps
- `_lag_target` omits deaths and factors.
- `_rejuvenate_current` hard-codes `use_full_lag = False`.
- No detailed-balance test exists for the full target.

## 7. Recommendation
Implement and validate in scratch first; do not flip `use_full_lag` until the above tests pass.