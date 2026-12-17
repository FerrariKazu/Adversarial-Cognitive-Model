# MULMON_M2_DATA_AUDIT

## Dataset reconciliation

- Supplied test partition: `MulMON_REPRODUCTION/mulmon_datasets/clevr/clevr_mv/clevr_mv_test.json`, 200 scenes, 10 views per scene.
- Train partition: `clevr_mv_train.json`, 1500 scenes. The earlier 1,500 figure referred to the train split, not test.
- M1/M2 use the complete supplied test partition (scenes 0..199) in natural order. No subset selection beyond the full test split.

## Checkpoint

- Path: `MulMON_REPRODUCTION/logs/mv_MulMON_log/saved_models/checkpoint-epoch2000.pth`
- SHA256: `e472efb46b1c2377a6c5e60d899421a1a00ce9df5725128dfffbedf444d56ebd`
- Source revision: `2175dcf5ec908d7ff4822b24eea3af1d70e7776a`

## View selection

- Observation pool view indices: [0,1,2,3,4].
- Held-out query view indices: [5,6,7,8,9], identical across all episodes/policies.
- Observation budgets/episodes:
  - distinct5: [0,1,2,3,4]
  - repeated5: [0,0,0,0,0]
  - mixed_dup_early: [0,0,1,2,3]
  - mixed_dup_late: [0,1,2,3,3]
  - mixed_dup_interleaved: [0,1,0,2,1]

## RNG handling

- Global seed default 0 via `utils.set_random_seed`.
- Bounded repeatability check (seeds 0,1,2; 20 scenes): sequential_k5 query RMSE means 0.0435, 0.0434, 0.0437. Stochastic variation does not change conclusions.
- Exact replay requires fixed RNG state; ledger stores RNG state reference (hash) and full state in state store.

## Populations

- 200 test scenes, no G5/CO3D access, no exposed populations.
- M2 evaluation: 200 scenes × 5 episodes × 2 policies = 2000 episode-runs.
