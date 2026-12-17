# Stage 1C

**Status:** HISTORICAL · **Version:** 1.1 · **Date:** 2026-11-26

## Result

Final evaluation completed; **RHAN advantage not supported**.

| Quantity | Value |
|---|---|
| RHAN mean accuracy | 0.8933 |
| mean-feature LR | 0.9100 |
| Paired difference | −0.0167 |
| 95% CI | [−0.0433, +0.0067] |
| Bootstrap p | 0.194 |
| Per-seed | −0.030, 0.000, −0.020 |

No secondary comparison survived Holm correction; frozen abstention rules gave no
selective-prediction advantage. The test partition is exposed.

## What it establishes

The tested recurrent architecture did not beat the strongest aggregation baseline
on this task. This is a negative scientific finding, not a software failure.

## What it does not establish

- That the FL-RBPF target architecture will fail (it was not tested).
- That recurrence is impossible in principle.
- That the exposed test partition can be reused as a holdout.
- That certified near-duplicate handling was tested. Stage 1C tested exact repeats
  and dataset-level near-duplicate leakage, not a certified near-duplicate
  condition (ADR-015).

## Blueprint consequence

Use mean-feature LR as the mandatory baseline. Do not claim RHAN superiority
without a new, untouched evaluation. Do not use Stage 1C test data.

Source: `research/stage1c_scientific_closeout_v1/README.md`; certified
near-duplicate boundary: ADR-015 and
`research/stage1c_eval_amendment_v1/claims_and_limitations_register.md`.
