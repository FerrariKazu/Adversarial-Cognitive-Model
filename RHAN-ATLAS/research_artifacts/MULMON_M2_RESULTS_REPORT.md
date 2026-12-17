# MULMON_M2_RESULTS_REPORT

## Reference baseline (M2-A)

M1 sequential results on 200 scenes: query RMSE 0.0653 (1 view) to 0.0465 (5 distinct views); query mIoU 0.6510 to 0.7299. Repeated 5 views: 0.0528 RMSE. These remain the reference.

## M2-B passive ledger invariance

- 10 scenes × 2 episodes compared original vs passive ledger.
- Max abs state diff: 0.0. Max abs query recon diff: 0.0.
- Passive ledger is prediction-invariant.

## M2-C duplicate handling

| Episode | Policy | Query RMSE | Query mIoU | Updates processed | Duplicates |
|---|---|---:|---:|---:|---:|
| distinct5 | passive | 0.0461 | 0.7334 | 5.0 | 0 |
| distinct5 | suppress | 0.0463 | 0.7323 | 5.0 | 0 |
| repeated5 | passive | 0.0523 | 0.7147 | 5.0 | 4 |
| repeated5 | suppress | 0.0671 | 0.6432 | 1.0 | 4 |
| mixed_dup_early | passive | 0.0467 | 0.7302 | 5.0 | 1 |
| mixed_dup_early | suppress | 0.0473 | 0.7285 | 4.0 | 1 |
| mixed_dup_late | passive | 0.0475 | 0.7288 | 5.0 | 1 |
| mixed_dup_late | suppress | 0.0475 | 0.7284 | 4.0 | 1 |
| mixed_dup_interleaved | passive | 0.0469 | 0.7263 | 5.0 | 2 |
| mixed_dup_interleaved | suppress | 0.0490 | 0.7209 | 3.0 | 2 |

## Paired comparisons

- distinct5 suppress vs passive: RMSE diff +0.0011 (95% CI -0.0021, +0.0050); mIoU diff -0.0012 (CI -0.0043, +0.0018). No significant effect.
- repeated5 suppress vs passive: RMSE diff +0.0681 (CI +0.0565, +0.0823); mIoU diff -0.0716 (CI -0.0836, -0.0602). Suppressing duplicates significantly harms.
- mixed_dup_interleaved suppress vs passive: RMSE diff +0.0020 (CI +0.0010, +0.0031); mIoU diff -0.0054 (CI -0.0107, -0.0003). Small but significant harm.
- other mixed episodes: CIs contain zero.

## Repeated observations

- Repeated5 passive RMSE 0.0523 vs distinct5 0.0461: repeated processing improves over one view but is worse than distinct views (diff +0.0279 RMSE, CI +0.0208, +0.0361; mIoU diff -0.0187, CI -0.0246, -0.0133). Part of the gain is update count; complementary evidence contributes beyond count.

## Duplicate detection

- Exact-hash detector accuracy: 1.00 on all episodes (5000 checks).

## Statistics

- 200 scenes, paired scene-level differences, 10,000 bootstrap resamples.
- Stochastic variation across seeds negligible (RMSE means 0.0435/0.0434/0.0437 on 20-scene subset).
