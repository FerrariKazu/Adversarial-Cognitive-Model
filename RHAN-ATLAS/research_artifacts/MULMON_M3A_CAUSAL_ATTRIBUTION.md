# MULMON_M3A_CAUSAL_ATTRIBUTION

## Method

For each observation in a 5-view distinct sequence (100 scenes):
- Save state B_t and RNG.
- Process observation -> B_{t+1}.
- Restore B_t/RNG.
- Run counterfactual branch without observation (state remains B_t).
- Compare states and held-out query RMSE.

## Results (means over 100 scenes)

| Step | Mean state change (L2) | Mean query RMSE delta (without - with) | Mean per-slot change |
|---|---:|---:|---|
| 0 | 45.72 | 0.0773 | ~16.2 each |
| 1 | 11.46 | 0.0158 | ~3.7 each |
| 2 | 6.32 | 0.0036 | ~2.1 each |
| 3 | 5.05 | 0.0023 | ~1.8 each |
| 4 | 4.48 | 0.0010 | ~1.6 each |

## Findings

- Observation-level causal influence is established: every observation changes the state and usually improves query prediction.
- Influence is strongly front-loaded: first observation dominates; later observations have small but positive marginal effects.
- Slot-level state changes are balanced across all 7 slots; no slot is frozen. Permutation ambiguity is not resolved; slot correspondence is tracked only via evaluation-time Hungarian matching.
- Semantic attribution and feature-level causal attribution are not established; only observation-level and slot-level changes are measured.

## Limitations

- Query evaluation uses stochastic sampling with fixed seeds; small residual stochastic variation may remain.
- Slots are not matched across states beyond aggregate norms; decoded component/mask matching for slot correspondence was not performed in this phase.
