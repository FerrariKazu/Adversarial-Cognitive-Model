# HANDBACK WP06 r3 - Looped world model, play sampler, latent planner

Commit: `c4006a7` (review changes implemented on the approved design).

## Files changed
- `rhan/world_model/looped.py`: `LoopedPredictor` (sibling `nn.Module`), `LoopedPredictorConfig`,
  `FixedDepthExit`, `UncertaintyExit`, `looped_world_loss`, `train_looped_predictor`.
- `rhan/world_model/play_data.py`: `PlayDataSampler`, `make_play_windows`, `PlayWindows`.
- `rhan/world_model/latent_planner.py`: `LatentPlanningPolicy`.
- `rhan/world_model/modelset.py`: `predictor_kind` in `world_set.json` (default `"world_model"` so old runs load);
  `"looped"` dispatches to `LoopedPredictorConfig`/`LoopedPredictor`; state-dict load uses `weights_only=True`.
- `rhan/world_model/__init__.py`: exports (planner lazy to avoid a package cycle).
- `rhan/active_perception/{types,evaluate}.py`: added optional `EpisodeResult.predictor_calls` (default 0).
- `rhan/orchestration/{cfg_looped_wm,stage_looped_wm}.py`: S12 config/runner (not wired in registry/configs).
- `tests/synthetic/test_w6_looped.py`: new tests.
- `docs/dev/integration/INTEGRATION_WP06.md`: wiring notes.

## Review changes addressed
1. `UncertaintyExit` uses per-sample uncertainty `(B,)`; exit selection returns a per-sample LongTensor and
   selected outputs are gathered per sample. Test compares sample outputs alone vs in a batch (identical).
2. Returned dict has one `"z"` key.
3. Sibling `nn.Module` (not a `WorldModel` subclass); `predictor_kind` field added to `ModelSet`.
4. Storage is `state_dict` + config JSON; load uses `torch.load(..., weights_only=True)`.
5. Play sampler requires `role=TRAIN` and verifies every row is in the TRAIN part via `allowed_rows` or
   `parts` (else `LeakageError`); no `labels` parameter; tripwire test kept.
6. Latent planner has `max_predictor_calls` per decision, records calls on the policy, in the action note and
   `EpisodeResult.predictor_calls`; compared with `greedy_ig` only through `compare_policies` on identical
   episodes; no thresholds.

## Tests run
- `python3 -m pytest tests/synthetic/test_w6_looped.py -q` -> 13 passed.
- `python3 -m pytest tests/synthetic/test_w5_active_perception.py::test_run_episode_is_reproducible tests/synthetic/test_w5_active_perception.py::test_offline_replay_comparison_runs_all_policies_under_equal_conditions -q` -> 2 passed.
- `test_w1_representations.py` run as a regression probe showed 2 pre-existing CUDA/CPU device failures
  in `rhan/objects/slots.py` (not caused by WP06); not fixed here.

## Not exercised
- No real-data training or real weights; all fixtures are synthetic tensors / simulator.
- S12 is not registered in `configs.py`/`registry.py` (left for Claude per design); tested with a synthetic S0
  fixture and direct `StageContext`.
- Looped GRU variant is rejected by config (`kind='transformer'` only, documented).
- AnyUp/DINOv3 real weights are not exercised (WP08).

## Licences
No new dependency, model, dataset or vendored file for WP06; existing numpy/torch/scipy only.

## Open questions
None blocking. S12 remains an extension stage (not in `run_all`); registry/config wiring and readiness-table
entries are for Claude.
