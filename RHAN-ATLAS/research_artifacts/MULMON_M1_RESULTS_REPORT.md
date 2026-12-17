# MULMON_M1_RESULTS_REPORT

## Dataset and evaluation scope

- Test scenes evaluated: 200 (all available `clevr_mv` test scenes).
- Views per scene: 10.
- Observation pool: views 0-4; held-out query views: 5-9.
- Budgets: 1, 2, 3, 5 views.
- Primary endpoint: query-view reconstruction and segmentation.

## Primary results (query views)

| Condition | Budget | Query RMSE mean ± sd | Query mIoU mean ± sd |
|---|---:|---:|---:|
| Sequential | 1 | 0.0653 ± 0.0209 | 0.6510 ± 0.0889 |
| Sequential | 2 | 0.0527 ± 0.0156 | 0.7089 ± 0.0573 |
| Sequential | 3 | 0.0489 ± 0.0136 | 0.7218 ± 0.0485 |
| Sequential | 5 | 0.0465 ± 0.0125 | 0.7299 ± 0.0415 |
| Last-view-only | 5 | 0.0742 ± 0.0245 | 0.6026 ± 0.1100 |
| Repeated-view | 5 | 0.0528 ± 0.0162 | 0.7154 ± 0.0492 |
| Reversed order | 5 | 0.0462 ± 0.0117 | 0.7314 ± 0.0399 |
| Random permutation | 5 | 0.0459 ± 0.0118 | 0.7319 ± 0.0393 |

## Key paired comparisons (scene-level, 95% bootstrap CI)

- Sequential 5 vs 1 view, query RMSE improvement: 0.0188, 95% CI [0.0167, 0.0210].
- Sequential 5 vs 1 view, query mIoU improvement: 0.0789, 95% CI [0.0678, 0.0901].
- Sequential 5 vs last-view-only 5, query RMSE improvement: 0.0277, 95% CI [0.0251, 0.0304].
- Sequential 5 vs last-view-only 5, query mIoU improvement: 0.1273, 95% CI [0.1137, 0.1409].
- Sequential 5 vs repeated-view 5, query RMSE improvement: 0.0063, 95% CI [0.0046, 0.0080].
- Sequential 5 vs repeated-view 5, query mIoU improvement: 0.0145, 95% CI [0.0091, 0.0201].
- Reversed 5 vs sequential 5, query RMSE difference: 0.0003, 95% CI [-0.0004, 0.0011].
- Reversed 5 vs sequential 5, query mIoU difference: 0.0015, 95% CI [-0.0028, 0.0060].

## Findings

1. MulMON improves as additional distinct views arrive. Query RMSE decreases monotonically from 0.0653 (1 view) to 0.0465 (5 views); query mIoU increases from 0.6510 to 0.7299.
2. The gain is not merely the last view. Last-view-only at 5 views is substantially worse than 5-view accumulation (RMSE 0.0742 vs 0.0465).
3. Complementary observations contribute more than repetition. Repeated first-view processing reaches 0.0528 RMSE, intermediate between 1 and 5 distinct views, and remains worse than distinct 5-view accumulation.
4. Observation order has a small population-level effect. Mean differences between forward, reversed, and seeded random order are near zero with bootstrap intervals containing zero. Per-scene variation is small but nonzero (max RMSE spread 0.0545, max mIoU spread 0.1928 across the three orders).
5. All views improve the shared slot state; reconstruction and segmentation gains are paired at the scene level.

## Secondary endpoints

Observed-view reconstruction and segmentation also improve with additional observations, consistent with the query-view primary endpoint. Exact secondary aggregates are stored in `MULMON_M1_RESULTS.json`.

## Limitations

- Test split has 200 scenes, not 1500; train split has 1500.
- No full 2000-epoch training reproduction.
- Query reconstruction is stochastic due to latent sampling; reported means average over the model's sampling behavior.
- Slot identity remains implicit and is evaluated by Hungarian-style IoU matching, not supervised object identity.
- Results do not establish RHAN evidence-memory validity.
