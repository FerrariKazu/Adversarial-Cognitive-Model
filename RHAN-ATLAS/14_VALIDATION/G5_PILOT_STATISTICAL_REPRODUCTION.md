# G5 Pilot Statistical Reproduction (Independent Re-analysis)

**Status:** DEVELOPMENT-ONLY AUDIT · NO H-7 FREEZE · NO H-8 · NO HOLDOUT ACCESS · NO GIT COMMIT

**Correction (2026-12-06, owner decision: holdout sealed):** The 20-sequence-pilot figures "~23% power / MDE 0.1566" cited in this document are superseded. Current estimate at holdout composition: SE ≈ 0.019, power ~67% at true Δ2 = 0.14, ~80% at 0.148. The 23%/0.1566 figures remain as historical 20-seq-pilot arithmetic; do not use them for current planning. Development result labelled EXPLORATORY (Δ2 0.144–0.148, LCB ≈ 0.099), not a confirmatory negative.
**Date:** 2026-12-05
**Source artifacts (read-only):** `G5_POST_TRAINING_AUDIT.json` (sha256 db228516...), `G5_DEV_SPLIT_MANIFEST.json` (sha256 d05e0837...), `G5_RHAN_TRAINING_RESULTS.json`
**Reproduction script:** `scratch/g5_remediation/analyze.py`
**Computed values:** `scratch/g5_remediation/analysis_results.json`

## 1. Membership reconstruction

- Calibration: 20 sequences, 80 frames (4/seq), 10 categories × 2 seq.
- Pilot: 20 sequences, 80 frames (4/seq), 10 categories × 2 seq.
- Train: 100 sequences, 788 frames.
- Total development sequences: 140. No overlap with holdout (development data only).
- Cross-split content duplicates: 0 (verified in manifest).
- The 160 "validation"-tagged frames = 80 calibration + 80 pilot. The original calibration script (`scripts/g5_calibrate_rhan.py`) filtered `split=="validation"` and therefore fit on the mixed population.

## 2. Paired pilot statistics (sequence-level, S-02 estimand)

Primary estimand: category-balanced macro of per-sequence AP50 (10 categories, equal weight).

| Measurement | Δ1 RHAN − prior-only | Δ2 RHAN − DINOv2 |
|---|---:|---:|
| Mean improvement | 0.3443 | 0.1208 |
| Paired variance (ddof=1, n=20) | 0.0911 | 0.1640 |
| SD | 0.3018 | 0.4050 |
| SE (iid, n=20) | 0.0675 | 0.0906 |

Per-sequence AP50 values are recorded verbatim in `G5_POST_TRAINING_AUDIT.json` (`trained_model_pilot.paired.per_sequence_ap50`). Category means and variances:

| Category | RHAN Δ1 mean | var (n=2) | RHAN Δ2 mean | var (n=2) |
|---|---:|---:|---:|---:|
| apple | 0.0419 | 0.0035 | -0.1248 | 0.0311 |
| banana | 0.6167 | 0.0417 | 0.1167 | 0.0417 |
| bottle | 0.3078 | 0.1636 | -0.3068 | 0.3209 |
| bowl | 0.8000 | 0.0050 | 0.7852 | 0.0084 |
| cake | 0.4409 | 0.0070 | 0.4409 | 0.0070 |
| cup | 0.1433 | 0.0230 | -0.3567 | 0.3085 |
| donut | 0.3750 | 0.2812 | 0.1250 | 0.0312 |
| orange | 0.2200 | 0.0225 | 0.1089 | 0.00005 |
| sandwich | 0.3587 | 0.2163 | 0.3587 | 0.2163 |
| vase | 0.1388 | 0.0009 | 0.0605 | 0.0001 |

## 3. Confidence bounds

| Method | Δ1 LCB95 | Δ2 LCB95 |
|---|---:|---:|
| Category-balanced bootstrap (1000 reps, seed 20261129) | 0.2723 | 0.0386 |
| Category-balanced bootstrap (2000 reps, seed 20261129) | 0.2724 | 0.0418 |
| Exact enumeration of 3^10 configs | 0.2720 | 0.0402 |
| Conventional t (df=19, pooled) | 0.2276 | -0.0358 |
| z (normal, pooled) | 0.2333 | -0.0282 |
| t (df=9, category means) | 0.2100 | -0.0796 |

The reported LCBs (0.2724, 0.0418) reproduce exactly at 2000 reps. The bootstrap is the approved S-09 procedure and remains authoritative. The discrepancy with the conventional t bound is due to different aggregation conventions, not arithmetic error.

## 4. Bootstrap discrepancy investigation

With 2 sequences per category, within-category resampling has only 3 distinct multisets per category, 3^10 = 59,049 distinct unordered configurations across 10 categories. The exact enumeration (0.0402 for Δ2) is close to the Monte Carlo bootstrap (0.0418 at 2000 reps; 0.0400 at 100,000 reps), confirming the bootstrap is computing the discrete percentile of a coarse distribution. The 5th percentile is sensitive to the extreme left tail of a distribution with only 3 support points per category.

Coverage diagnosis: with n=2 per category, the within-category variance is estimated with 1 degree of freedom; the bootstrap cannot reliably estimate the tail. The conventional t bound on 20 sequences (-0.0358) and on 10 category means (-0.0796) are more conservative. Neither clears +0.10 for Δ2.

**Conclusion:** Condition 2 does NOT clear +0.10 under any convention. The bootstrap LCB (+0.0418) is anti-conservative at this sample size; the true uncertainty is closer to the t-based bound. The frozen H-6 procedure is not silently replaced; this is documented for owner review. If the procedure itself is amended, that requires an owner-approved amendment.

## 5. Remaining pilot sequences

`G5_DEV_SPLIT_MANIFEST.json` designates 20 calibration + 20 pilot + 100 train. There are NO "remaining 30" pilot sequences. R2/R3C pilots (100 seqs each) are different model variants and cannot be pooled without re-evaluation on the current checkpoint. R3 future pilot is reserved, not acquired.

## 6. Variance decomposition for planning

- Pooled variance (20 seqs): 0.1640 (Δ2), 0.0911 (Δ1).
- Two-stage variance (within-category, per-category n=2): 0.00483 (Δ2), 0.00382 (Δ1). This is optimistic because sigma_c estimated with 1 df.
- Category-means variance (10 cat means): 0.1195 (Δ2), lower than sequence-level because averaging within category.

For confirmatory planning with n sequences per category (total N=K*n), Var(Delta)= (1/K^2) sum_c sigma_c^2 / n. Using pilot sigma_c: required ~1390 total. Using pooled variance: 2354. The honest range is 1390–2354 depending on variance assumption; more pilot data needed to narrow.

## 7. Joint probability (IUT)

- Bootstrap replicate correlation (Δ1, Δ2): 0.579.
- Fraction of replicates with both means > 0.10: 0.6835 (descriptive only).
- Compound outcome: FAIL (condition 2 fails).

## 8. Achievable power at 316

- Condition 1: ~1.00 power; MDE effect 0.1422.
- Condition 2: ~0.23 power; MDE effect 0.1566.
- Required n: condition 1 = 10; condition 2 = 2354.

## 9. Covariate adjustment

No justified efficiency gain beyond existing category stratification (2 seqs/category, no within-category covariate variation). Main lever is sample size.
