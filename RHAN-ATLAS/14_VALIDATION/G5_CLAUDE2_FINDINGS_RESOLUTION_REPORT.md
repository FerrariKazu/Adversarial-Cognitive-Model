# G5 Claude2 Findings Resolution Report

**Date:** 2026-12-05 · **Status:** DEVELOPMENT-ONLY · NO H-7/H-8 · NO GIT COMMIT

**Correction (2026-12-06, owner decision: holdout sealed):** The 20-sequence-pilot figures "~23% power / MDE 0.1566" cited in this document are superseded. Current estimate at holdout composition: SE ≈ 0.019, power ~67% at true Δ2 = 0.14, ~80% at 0.148. The 23%/0.1566 figures remain as historical 20-seq-pilot arithmetic; do not use them for current planning. Development result labelled EXPLORATORY (Δ2 0.144–0.148, LCB ≈ 0.099), not a confirmatory negative.

## 1. Reproduced findings

- Calibration invalid: T=68.4269 on 160 mixed frames (cal+pilot), all-positive labels. Reproduced.
- Variance/LCB discrepancy: bootstrap LCB anti-conservative at n=2/cat. Reproduced (exact enum 0.0402 vs reported 0.0418).
- No remaining 30 pilot sequences: confirmed (20 cal + 20 pilot only).
- Prereg draft required_n 1030 incorrect; corrected to 2354.
- Condition 2 underpowered: 2354 needed vs 316 available; MDE 0.1566 vs observed 0.1208.
- No covariate-adjustment efficiency gain available.

## 2. Partially correct / incorrect

- Claude2's bootstrap anti-conservative claim: correct in spirit but the bootstrap remains the approved procedure; amendment requires owner approval.
- "Condition 1 trivially satisfied": nominal n=10 is infeasible for 10-category coverage (needs ≥20). Documented.

## 3. T=68.4269 invalidity

Confirmed: mixed population (cal+pilot) + degenerate all-positive frame-level labels. Not a bound artifact. Preserved.

## 4. Correct calibration population and label semantics

Population: 20 cal sequences, 80 frames. Label semantics unresolved (A/B/C competing). Guard fixed for fail-closed membership. Exploratory refits: A T=1.0, B T=0.4409.

## 5. Reconstructed pilot statistics

Δ1 mean 0.3443, var 0.0911, LCB 0.2724 (PASS). Δ2 mean 0.1208, var 0.1640, LCB 0.0418 (FAIL). Full table in `G5_PILOT_STATISTICAL_REPRODUCTION.md`.

## 6. Bootstrap LCB interpretation

Approved procedure; anti-conservative at n=2/cat; exact enumeration 0.0402. Condition 2 fails under all conventions. Documented for owner review; not silently replaced.

## 7. Corrected power and sample-size

required_n_delta2 = 2354 (corrected from 1030). Two-stage optimistic 1390. Holdout 316 → power 0.23, MDE 0.1566.

## 8. Achievable power and MDE at actual population

Condition 1: power ~1.00, MDE 0.1422. Condition 2: power ~0.23, MDE 0.1566.

## 9. Additional development pilot data

Likely exists in 1,017-sequence inventory; requires exposure-ledger verification, masks, annotations. R2/R3C cannot be pooled (different variants). Feasible in principle; does not close confirmatory gap.

## 10. New confirmatory population necessary?

Only if Path A chosen. Path B proceeds with 316 and records MDE. Owner decision required.

## 11. Exact owner decision for H-7

Choose Path A (expand) or Path B (proceed with 316). Approve conventions, label semantics, resample seed. Then freeze, publish timestamp, then H-8 trigger phrase.

## 12. Shortest scientifically valid route to H-8

1. Owner decisions (conventions, label semantics, sample-size path, seed).
2. Fix calibration artifact with chosen label semantics.
3. Fill prereg identity/hash fields.
4. Freeze H-7, publish public timestamp.
5. Owner issues H-8 trigger phrase.
6. Open holdout once, run confirmatory G5.
