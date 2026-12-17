# RHAN_M5_FAILURE_ANALYSIS

## Exposure handling
- Recovery smoke test accessed 2 test scenes (indices not recorded in recovery report) plus DataLoader smoke tests.
- Conservative assignment: scenes 0..19 to development; final evaluation uses scenes 20..999 (980 scenes).

## Evaluation outcome
- Full benchmark completed on official GQN-Jaco test split.
- Primary endpoint: held-out query reconstruction RMSE.
- No segmentation (no GT labels in HDF5).
- Multi-axis policy did not demonstrate a consistent statistically significant advantage over baselines. At budget 1, multi-axis was significantly worse than original/chronological/uniform (95% bootstrap CI). One isolated significant improvement over original_mulmon at budget 2 only.

## Success criteria
1. Pipeline auditable: PASS.
2. Original baseline reproducible: PASS (checkpoint hash verified).
3. All observations retained: PASS (ledger retains all; scheduler selects subset for processing).
4. Online/offline boundaries: PASS (oracle separated; no query GT online).
5. Deterministic decisions: PASS.
6. Statistically supported advantage: NOT DEMONSTRATED.
7. No leakage/extra compute: PASS.
8. No unacceptable degradation: PARTIAL (multi-axis degraded vs baselines at budget 1).
9. Resource overhead measured: PASS (accounting).
10. Claims tested: PASS (full population).

## Notes
- Checkpoint filename epoch3000 vs stored epoch4000 provenance inconsistency recorded; loading unaffected.
- No training or fine-tuning performed.