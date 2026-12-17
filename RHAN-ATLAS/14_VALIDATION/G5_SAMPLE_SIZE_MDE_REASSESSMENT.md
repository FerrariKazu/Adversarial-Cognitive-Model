# G5 Sample Size and MDE Reassessment

**Status:** DEVELOPMENT-ONLY · NO H-7 FREEZE · NO GIT COMMIT

**Correction (2026-12-06, owner decision: holdout sealed):** The 20-sequence-pilot figures "~23% power / MDE 0.1566" cited in this document are superseded. Current estimate at holdout composition: SE ≈ 0.019, power ~67% at true Δ2 = 0.14, ~80% at 0.148. The 23%/0.1566 figures remain as historical 20-seq-pilot arithmetic; do not use them for current planning. Development result labelled EXPLORATORY (Δ2 0.144–0.148, LCB ≈ 0.099), not a confirmatory negative.

## 1. Reproduction of existing calculation

Prereg draft recorded `required_n_normal_approx_delta2 = 1030`. Recomputation with margin-based formula (one-sided, alpha=0.05, power=0.80, margin=0.10):

n = ceil(((z_{1-alpha}+z_power)*sd/(effect-0.10))^2)

For Δ2: effect=0.1207564, sd=0.404985 (sqrt 0.164014), gap=0.0207564.
z_alpha=1.6449, z_power=0.8416. raw = 2353.66 → ceil 2354.

The draft's 1030 used z_alpha only (≈50% power) instead of z_alpha+z_power. **Corrected to 2354** in the draft (sample_size stays null/unresolved; this is planning arithmetic, not a resolved sample size).

For Δ1: effect=0.3443, sd=0.3018, gap=0.2443 → required n = 10 (raw 9.44).

## 2. Category-balanced (two-stage) variance

For K=10 categories, Var(Delta_hat) = (1/K^2) sum_c sigma_c^2 / n_c.

Per-category paired-difference variances (n=2 each, ddof=1):

| Category | sigma_c^2 (Δ2) | sigma_c^2 (Δ1) |
|---|---:|---:|
| apple | 0.0311 | 0.0035 |
| banana | 0.0417 | 0.0417 |
| bottle | 0.3209 | 0.1636 |
| bowl | 0.0084 | 0.0050 |
| cake | 0.0070 | 0.0070 |
| cup | 0.3085 | 0.0230 |
| donut | 0.0312 | 0.2812 |
| orange | 0.00005 | 0.0225 |
| sandwich | 0.2163 | 0.2163 |
| vase | 0.00014 | 0.00089 |

Sum sigma_c^2 (Δ2) = 0.9654. With equal n per category (m per cat, total N=10m):
Var = 0.9654 / (100 * m) = 0.09654 / N. sd = sqrt(0.09654/N).

Required total N (pilot sigma_c): ceil(((1.6449+0.8416)*sqrt(0.09654)/(0.1207564-0.10))^2) = 1380 (m=138 per category).

This is optimistic: sigma_c estimated with 1 df. Conservative (pooled) gives 2354.

## 3. Both co-primary comparisons

| Quantity | Δ1 (vs prior) | Δ2 (vs DINOv2) |
|---|---:|---:|
| Mean Δ | 0.3443 | 0.1208 |
| Paired variance (pooled) | 0.0911 | 0.1640 |
| Required n (pooled, margin) | 10 | 2354 |
| Required n (two-stage, pilot sigma_c) | 1 (coverage min 20) | ~1380 |
| Achievable power at 316 | ~1.00 | ~0.23 |
| MDE effect at 316 (one-sided) | 0.1422 | 0.1566 |
| MDE effect at 316 (two-sided) | 0.1476 | 0.1638 |
| Condition LCB > 0.10 | PASS | FAIL |

## 4. Condition 1 audit

Required n=10 nominally, but 10 sequences cannot provide 2 per category across 10 categories (needs ≥20). Variance-estimation requirement: with 2 per category, sigma_c has 1 df. Condition 1 passes comfortably (LCB 0.2724) but the nominal n=10 is not a feasible design; minimum feasible is 20 (2/category). Do not describe condition 1 as "trivially satisfied" without noting the category-coverage constraint.

## 5. Sensitivity table (Δ2, one-sided alpha=0.05, target power 0.80, margin +0.10)

z_alpha=1.6448536269514722, z_power=0.8416212335729143. n = ceil(((z_alpha+z_power)*sigma/(delta-0.10))^2).

| True Δ2 | Pooled (sigma=sqrt(0.1640)) req n | Pooled power @316 | Two-stage (sigma=sqrt(0.09654)) req n | Two-stage power @316 |
|---:|---:|---:|---:|---:|
| 0.1200 | 2536 | 0.2215 | 1493 | 0.3083 |
| 0.1208 | 2344 | 0.2321 | 1380 | 0.3246 |
| 0.1300 | 1127 | 0.3714 | 664 | 0.5285 |
| 0.1400 | 634 | 0.5442 | 374 | 0.7401 |
| 0.1500 | 406 | 0.7088 | 239 | 0.8880 |
| 0.1700 | 207 | 0.9233 | 122 | 0.9909 |
| 0.2000 | 102 | 0.9970 | 60 | 1.0000 |

MDE at n=316 (one-sided, power 0.80): pooled 0.1566; two-stage 0.1435.

The earlier report's claim that true Δ2=0.15 requires ~560 (pooled) was wrong; corrected value is 406. The 560 figure used an arithmetic slip; the table above is authoritative.

This is a sensitivity table, not a selection of an alternative effect size. The preregistered margin remains +0.10 and the assumed true effect for planning remains the pilot point estimate 0.1208.

## 6. Defensible sample-size range (chi-square on pooled within-category variance)

Pooled within-category variance s_p^2 = (1/10) sum_c sigma_c^2 = 0.096536 (df=10).

95% chi-square interval: [0.0471, 0.2973] → required N [677, 4267] (central 1386).
90% chi-square interval: [0.0527, 0.2450] → required N [757, 3516] (central 1386).

(Using delta=0.1207564 for planning; z values as above.)

The stated expectation of ~750-3500 corresponds to the 90% interval; the task-requested 95% interval gives ~677-4267. Both are reported; do not conflate. The central value ~1386 is robust.

The 1390-2354 figure in earlier text mixed two different variance definitions and is not a confidence interval; replace with the chi-square interval above plus the pooled-variance figure (2354). What each represents:
- 2354: pooled per-sequence variance (0.1640), conservative planning figure.
- 1386: two-stage point estimate (pilot sigma_c), optimistic.
- 677-4267 (95% CI) / 757-3516 (90% CI): uncertainty range around the two-stage estimate from per-category variance sampling noise (10 df).

Flag: this assumes the true effect equals the pilot point estimate (0.1208). This is fragile because the gap to the margin (0.021) is much smaller than the pilot SE (~0.05-0.09). A small downward shift in the true effect inflates required n sharply (see sensitivity table: 0.12 → 2536 pooled / 1493 two-stage).

## 7. IUT semantics

Approved Option B: reject H0 only if both condition LCBs > +0.10. No Bonferroni (not in contract). Joint probability of both means >0.10 across bootstrap replicates = 0.6835 (descriptive). Compound FAIL on observed (condition 2 fails).

## 8. Planning assumptions (separated)

- Required margin: +0.10 (frozen, unchanged).
- Observed pilot mean Δ2: 0.1208.
- Assumed true effect for planning: 0.1208 (pilot point estimate; conservative alternative would be lower).
- Pilot variance estimate: 0.1640 pooled (or 0.9654 sum of per-category).
- Conservative variance for planning: pooled 0.1640 (upper-ish).
- Target power: 0.80.
- Available sample size: 316 (holdout capacity).

## 9. Conclusion

Condition 2 is the binding constraint. Holdout of 316 gives ~23% power (pooled) and MDE 0.1566. Required ~2354 (pooled) or ~1380 (two-stage optimistic, 95% CI 677-4267). Owner must choose: expand population, record unresolved MDE, or change comparator (not recommended).

## Changelog (2026-12-05 follow-up)
- Removed placeholder tilde-question marks and the garbled formula line; replaced with computed values and formulas.
- Corrected sensitivity figure: true Δ2=0.15 requires 406 (pooled) / 239 (two-stage), not ~560.
- Added sensitivity table across Δ2 in {0.12,0.1208,0.13,0.14,0.15,0.17,0.20}.
- Replaced "1390-2354" range with chi-square interval (677-4267 at 95%, 757-3516 at 90%).
