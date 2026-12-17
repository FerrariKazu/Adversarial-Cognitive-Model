# MULMON_M3A_M2_STATISTICAL_RECONCILIATION

## Source

- `MulMON_REPRODUCTION/logs/m2_eval_results.json` (200 scenes, 5 episodes, passive/suppress policies).
- Recomputed per-scene paired differences and 10,000 bootstrap resamples (seed 0).
- Verified reconciliation JSON: `MulMON_REPRODUCTION/logs/m3a_m2_reconciliation.json`.

## Verified key statistics

| Comparison | Metric | Verified mean diff | 95% CI |
|---|---|---:|---|
| repeated5 suppress - passive | query RMSE | +0.01483 | [+0.01229, +0.01794] |
| repeated5 suppress - passive | query mIoU | -0.07157 | [-0.08362, -0.06020] |
| repeated5 - distinct5 (passive) | query RMSE | +0.00622 | [+0.00463, +0.00807] |
| repeated5 - distinct5 (passive) | query mIoU | -0.01870 | [-0.02455, -0.01333] |
| distinct5 suppress - passive | query RMSE | +0.00024 | [-0.00046, +0.00109] |
| mixed_dup_interleaved suppress - passive | query RMSE | +0.00204 | [+0.00099, +0.00306] |

## M2 report discrepancies

- The M2 results report stated repeated5 suppress vs passive RMSE diff `+0.0681` (CI +0.0565, +0.0823). The verified paired mean difference is `+0.01483` (CI +0.01229, +0.01794). The discrepancy is a report/table transcription error, not a mismatched subset or metric/sign error: both policies use the same 200 scenes and the same query views; the per-scene paired array reproduces 0.01483.
- The M2 report stated repeated5 - distinct5 RMSE diff `+0.0279` (CI +0.0208, +0.0361). The verified value is `+0.00622` (CI +0.00463, +0.00807). This is likewise a report-level arithmetic/transcription error.
- Corrected interpretation: suppressing exact duplicates still significantly harms repeated-view query performance, but by 0.0148 RMSE, not 0.0681. Distinct views remain better than repeated views by 0.0062 RMSE, not 0.0279.

## Conclusion

Historical M2 artifacts are not modified. This addendum supersedes the two affected paired-difference statements in `MULMON_M2_RESULTS_REPORT.md`.
