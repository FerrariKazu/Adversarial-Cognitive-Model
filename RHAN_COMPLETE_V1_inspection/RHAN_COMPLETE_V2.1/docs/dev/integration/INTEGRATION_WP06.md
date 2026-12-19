# INTEGRATION_WP06 - Looped world model, play sampler, latent planner (S12)

## Modules
- `rhan/world_model/looped.py`: `LoopedPredictor`, `LoopedPredictorConfig`, `FixedDepthExit`,
  `UncertaintyExit`, `looped_world_loss`, `train_looped_predictor`.
- `rhan/world_model/play_data.py`: `PlayDataSampler`, `make_play_windows`, `PlayWindows`.
- `rhan/world_model/latent_planner.py`: `LatentPlanningPolicy`.
- `rhan/orchestration/cfg_looped_wm.py`: `LoopedWMConfig`.
- `rhan/orchestration/stage_looped_wm.py`: `run_s12(ctx) -> StageOutcome`.

## Claude wiring (frozen/central files, NOT edited here)
- Add `S12` to `EXT_STAGE_CONFIGS` in `rhan/orchestration/configs.py`, importing `LoopedWMConfig`.
- Register `StageSpec("S12", ..., run_s12, requires=("S0", "S2"), ...)` in `rhan/orchestration/registry.py`
  as an extension stage (not in `run_all`).
- `LoopedPredictorConfig` subclasses `PredictorConfig`; `ModelSet` saves/loads it with
  `predictor_kind="looped"` in `world_set.json`. Old runs without the field default to `"world_model"`.
- `EpisodeResult` has a new optional `predictor_calls: int = 0` field; `LatentPlanningPolicy` records its
  predictor calls there and in each step note.
- `S12` reports per-exit `exit_{i}_nll`, `exit_{i}_mse`, `exit_{i}_vis`,
  `selected_exit_distribution`, `skill_vs_persistence_nll`, `param_count`, and invariants
  `no_future_leakage`, `weight_tying_param_count_independent_of_T`, `gradient_flows_to_all_exits`.
- Stage is report-only; no gate thresholds; no identity change for default `RunConfig` (`11b15c29bc4016d4`).

## Licence
No new model/dependency; uses existing torch/numpy/scipy.
