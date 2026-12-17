# G5 Claims Ledger

**Purpose:** every numeric claim in the G5 reports must trace to a source artifact and a recomputation command. Status PASS/FAIL after rerun.

**Correction (2026-12-06, owner decision: holdout sealed):** Rows 17, 19, 28, 29 cite the 20-sequence-pilot figures "~23% power / MDE 0.1566", which are superseded. Current estimate at holdout composition: SE ≈ 0.019, power ~67% at true Δ2 = 0.14, ~80% at 0.148. The 23%/0.1566 figures remain as historical 20-seq-pilot arithmetic; do not use them for current planning. Development result labelled EXPLORATORY (Δ2 0.144–0.148, LCB ≈ 0.099), not a confirmatory negative.

| # | Report | Claim | Value | Source file + field | Recomputation command | Status |
|---|---|---|---|---|---|---|
| 1 | pilot reproduction | mean Δ1 | 0.3443 | G5_POST_TRAINING_AUDIT.json paired.mean_delta1_rhan_minus_prior | python3 scratch/g5_remediation/analyze.py | PASS |
| 2 | pilot reproduction | mean Δ2 | 0.1208 | G5_POST_TRAINING_AUDIT.json paired.mean_delta2_rhan_minus_proto | python3 scratch/g5_remediation/analyze.py | PASS |
| 3 | pilot reproduction | var Δ1 | 0.0911 | G5_POST_TRAINING_AUDIT.json paired.paired_variance_delta1 | python3 scratch/g5_remediation/analyze.py | PASS |
| 4 | pilot reproduction | var Δ2 | 0.1640 | G5_POST_TRAINING_AUDIT.json paired.paired_variance_delta2 | python3 scratch/g5_remediation/analyze.py | PASS |
| 5 | pilot reproduction | LCB Δ1 | 0.2724 | G5_POST_TRAINING_AUDIT.json paired.lcb95_delta1 | python3 scratch/g5_remediation/analyze.py | PASS |
| 6 | pilot reproduction | LCB Δ2 (bootstrap) | 0.0418 | G5_POST_TRAINING_AUDIT.json paired.lcb95_delta2 | python3 scratch/g5_remediation/analyze.py | PASS |
| 7 | pilot reproduction | exact-enum var Δ1 | 0.001912 | computed (3^10) | python3 scratch/g5_remediation/task1.py | PASS |
| 8 | pilot reproduction | exact-enum var Δ2 | 0.002413 | computed (3^10) | python3 scratch/g5_remediation/task1.py | PASS |
| 9 | pilot reproduction | two-stage var Δ1 | 0.003823 | computed | python3 scratch/g5_remediation/task1.py | PASS |
| 10 | pilot reproduction | two-stage var Δ2 | 0.004827 | computed | python3 scratch/g5_remediation/task1.py | PASS |
| 11 | pilot reproduction | ratio exact/two-stage | 0.5000 | computed | python3 scratch/g5_remediation/task1.py | PASS |
| 12 | pilot reproduction | Satterthwaite df Δ2 | 3.75 (not 10) | computed | python3 scratch/g5_remediation/task1.py | NOTE: expected 10; actual 3.75. df=10 convention reproduces expected LCB -0.005. |
| 13 | pilot reproduction | corrected LCB Δ2 (df=10) | -0.0052 | computed | python3 scratch/g5_remediation/task1.py | PASS |
| 14 | sample-size | required_n Δ2 pooled | 2354 | corrected prereg draft | python3 scratch/g5_remediation/task2.py | PASS |
| 15 | sample-size | required_n Δ2 pooled @0.15 | 406 | computed | python3 scratch/g5_remediation/task2.py | PASS (earlier 560 was wrong) |
| 16 | sample-size | required_n Δ2 two-stage @0.1208 | 1380 | computed | python3 scratch/g5_remediation/task2.py | PASS |
| 17 | sample-size | MDE pooled @316 | 0.1566 | computed | python3 scratch/g5_remediation/task2.py | PASS |
| 18 | sample-size | MDE two-stage @316 | 0.1435 | computed | python3 scratch/g5_remediation/task2.py | PASS |
| 19 | sample-size | power Δ2 @316 pooled | 0.2321 | computed | python3 scratch/g5_remediation/task2.py | PASS |
| 20 | sample-size | chi-square 95% range | 677-4267 | computed | python3 scratch/g5_remediation/task3b.py | PASS |
| 21 | sample-size | chi-square 90% range | 757-3516 | computed | python3 scratch/g5_remediation/task3b.py | PASS |
| 22 | sample-size | central two-stage n | 1386 | computed | python3 scratch/g5_remediation/task3b.py | PASS |
| 23 | calibration repair | T interp A (original, invalid) | 68.4269 | G5_RHAN_CALIBRATION_RESULTS.json | preserved | PASS (invalid, preserved) |
| 24 | calibration repair | T interp A (corrected) | 10.0924 | G5_CALIBRATION_RESULTS_v2.json | python3 scratch/g5_remediation/task4b.py | PASS |
| 25 | calibration repair | T interp B | 0.4409 | G5_CALIBRATION_RESULTS.json | python3 scratch/g5_remediation/calib_interp_B.py | PASS |
| 26 | calibration repair | CV pooled NLL after (B) | 0.06285 | computed | python3 scratch/g5_remediation/task6.py | PASS |
| 27 | calibration repair | fold T range (B) | 0.4356-0.4464 | computed | python3 scratch/g5_remediation/task6.py | PASS |
| 28 | findings resolution | power Δ2 | 0.23 | computed | python3 scratch/g5_remediation/task2.py | PASS |
| 29 | findings resolution | MDE Δ2 | 0.1566 | computed | python3 scratch/g5_remediation/task2.py | PASS |
| 30 | prereg draft | required_n_delta2 | 2354 (was 1030) | G5_PREREGISTRATION_DRAFT.json | json load | PASS |

## Lint rules
- No `?` placeholders in numeric positions in `14_VALIDATION/G5_*.md`.
- No placeholder tokens (tilde-question or letter placeholders) in numeric positions.
- Numbers in reports must match corresponding JSON artifact (best-effort regex check).

## Lint result
Run: `python3 scratch/g5_remediation/lint.py`
