# MULMON_M1_RECURRENT_STATE_ANALYSIS

## State representation

MulMON maintains a slot-latent distribution parameter `lmbda` of shape `[K, 2D]` with `K=7` slots and `D=16`. It is initialized from learned `lmbda0` and updated recurrently after each observation by `RefineNetLSTM`.

## Observed state behavior

- `lmbda` norm grows with each observation (mean first-view norm 48.8 to 66.4 after five views), indicating cumulative refinement rather than replacement.
- Mean L2 latent change between consecutive observations is 6.86 (averaged over all transitions), with per-slot changes in the range 2.01-2.50.
- All seven slots change on every update; no slot is completely frozen.
- State changes are paired with query-view reconstruction and segmentation improvements, so latent change is not merely drift.

## Reconstruction and segmentation improvement

- Query RMSE improves from 0.0653 (1 view) to 0.0465 (5 views).
- Query mIoU improves from 0.6510 to 0.7299.
- Marginal returns diminish after 3 views but remain positive at 5 views.

## Sensitivity to repeated observations

- Repeating the first view five times reaches 0.0528 query RMSE, worse than 0.0465 for five distinct views.
- Repeated views still improve over one view, so part of the gain is update count rather than complementary evidence; complementary evidence contributes an additional 0.0063 RMSE.

## Sensitivity to observation order

- Forward, reversed, and seeded random order produce nearly identical population means (RMSE 0.0465, 0.0462, 0.0459; mIoU 0.7299, 0.7314, 0.7319).
- Bootstrap intervals for order differences contain zero.
- Per-scene order spread is small on average (RMSE mean spread 0.0034, mIoU mean spread 0.0224) but can reach 0.0545 RMSE and 0.1928 mIoU for individual scenes.

## Slot assignment stability

- Segmentation mIoU is computed after Hungarian-style matching between predicted and ground-truth masks, so slot permutation is handled at evaluation time.
- The model does not enforce fixed slot-to-object identity; slot assignment can permute between views. The evaluation matching absorbs this permutation, but provenance cannot assume stable slot identity without additional tracking.

## Interpretation

The recurrent state accumulates useful information from distinct observations. Latent-state change alone is not treated as improvement; query-view prediction confirms that additional observations contribute useful information.
