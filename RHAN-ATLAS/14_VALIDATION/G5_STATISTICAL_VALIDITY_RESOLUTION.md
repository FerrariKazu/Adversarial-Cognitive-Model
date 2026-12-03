# Statistical Validity Resolution — Type-I Liberality, LCB Coverage and the Defensible Category Minimum

**Status:** PLANNING RESOLUTION · **S-09, S-02 AND THE +0.10 MARGIN UNCHANGED** ·
**NOTHING FROZEN** · **No confirmatory data · No training**
**Date:** 2026-11-29
**Evidence:** `G5_STATISTICAL_VALIDITY.json` (screening sweep at 400 resamples, confirmation at the
frozen 1,000 resamples). **Seed:** 20261129. **Reproduce:** `PYTHONPATH=. python
scripts/g5_statistical_validity.py`, plus the confirmation block recorded in the JSON.

---

## 1. The observed problem

The 2026-11-29 closure run measured type-I error at the +0.10 boundary of about 0.061 at the metadata
pool and about 0.100 at per-category n = 3, with one-sided 95 % LCB coverage below nominal at small n.
This study asks whether that is a Monte Carlo artifact, a resample-count artifact, or a real property
of the approved percentile bootstrap.

**It is real at small n.** Increasing outer repetitions narrows the intervals. Increasing bootstrap
resamples from 400 to the frozen S-09 value of 1,000 moves the metadata-pool coverage estimate from
0.939 to 0.947 (closer to nominal) but leaves n = 3 at **0.900**. Repetition count is not a fix for
systematic undercoverage.

## 2. Per-category sample size (balanced, 1,000 resamples)

| n per category | Type-I at Δ=+0.10 | Wilson 95 % CI | LCB coverage | Wilson 95 % CI |
|---:|---:|---|---:|---|
| 3 | **0.0923** | [0.0825, 0.1032] | **0.9000** | [0.8838, 0.9142] |
| 6 | 0.0787 | [0.0696, 0.0888] | 0.9340 | [0.9203, 0.9455] |
| 8 | 0.0650 | [0.0567, 0.0744] | 0.9333 | [0.9196, 0.9449] |
| 10 | 0.0580 | [0.0502, 0.0669] | 0.9360 | [0.9225, 0.9473] |
| metadata pool (min 10, max 40) | 0.0573 | [0.0496, 0.0662] | **0.9467** | [0.9341, 0.9569] |

The 400-resample sweep (n = 3…12) is in the JSON. Its shape is the same: type-I falls from ~0.106 at
n = 3 to ~0.056–0.064 at n ≥ 10, and coverage rises from ~0.909 to ~0.937–0.940.

## 3. The actual unequal pool and audit exclusions (400-resample screening)

| Population | Min category n | Type-I | Coverage |
|---|---:|---:|---:|
| Metadata pool 30/40/30/10/38/40/18/40/30/40 | 10 | 0.0508 | 0.9393 |
| Bowl loses 1 (10 → 9) | 9 | 0.0588 | 0.9367 |
| Bowl loses 2 (10 → 8) | 8 | 0.0604 | 0.9373 |
| 10 % proportional audit loss | 9 | 0.0540 | 0.9387 |
| Sensitivity pool (≥ 6 frames) | 9 | 0.0612 | 0.9380 |
| Bowl 3 / donut 4 | 3 | 0.0872 | 0.9087 |

At 1,000 resamples the sensitivity pool measures type-I **0.0536** [0.0454, 0.0631] and coverage
**0.9420** [0.9290, 0.9527]. Audit loss of one or two bowl sequences does **not** break the primary
pool; starving the binding categories does.

## 4. Category-specific variance, skew and heavy tails (1,000 resamples, metadata pool)

| Model | Type-I | Coverage |
|---|---:|---:|
| Homoscedastic σ = 0.30 (reference) | 0.0573 | 0.9467 |
| Bowl σ = 0.45, donut σ = 0.40, others 0.28 | 0.0596 [0.0510, 0.0696] | 0.9373 [0.9239, 0.9485] |
| Student-t, df = 3 | 0.0660 [0.0569, 0.0764] | 0.9413 [0.9283, 0.9521] |
| Skew-normal, skew = −4 | 0.0660 [0.0569, 0.0764] | 0.9400 [0.9268, 0.9509] |

Shape and heteroscedasticity add roughly 1 pp of boundary liberality and about 0.5–1 pp of coverage
loss at the pool level. They do not create the n = 3 failure, which is present under the normal model
already.

## 5. Resolution (operational; not a change to S-09 or the margin)

**Adopt a per-category planning floor of 8 sequences for any population used in primary inference,
with 10 preferred.** This is a design constraint on the sample, not a change to the acceptance rule,
the estimand, the margin or the bootstrap.

| Rule | Value | Basis |
|---|---|---|
| Minimum per-category n, primary analysis | **≥ 8** | type-I point estimate ≤ 0.07; coverage ≥ 0.93 with lower CI ≈ 0.92 |
| Preferred per-category n | **10** | type-I ≈ 0.058; coverage ≈ 0.936; no material gain above this |
| Minimum per-category n, sensitivity analysis | **≥ 8** | same procedure, same requirement; the ≥ 6-frame pool has min 9 pre-audit |
| Pre-audit compliance | primary min 10 (bowl), sensitivity min 9 (bowl) | both satisfy the floor |
| Post-audit compliance | recompute after H-2 | see stop conditions |

**Primary vs sensitivity, stated separately.** The primary analysis uses the ≥ 3-frame population
(316 sequences; bowl 10). The ≥ 6-frame sensitivity analysis is a **distinct reported population**
(194; bowl 9). Neither replaces the other, and the sensitivity result does not become the primary
estimand. Both must satisfy the ≥ 8 floor to be reported with nominal-interval language.

## 6. Explicit stop conditions

1. **Any primary category < 8 after H-2** → do not describe the interval as nominal; report the
   measured coverage shortfall and the achievable MDE, or invoke OD-D14-6. Do **not** reallocate
   from another category, drop the category, reduce the margin or change α.
2. **Bowl < 8** in either population → the binding category has failed; same rule.
3. **Bowl at 8–9** → permitted, with the ~0.94 coverage caveat recorded in the preregistration.
4. **Sensitivity population cannot reach 8 in any category** → report it as underpowered and do not
   present it as a confirmation-strength analysis.
5. **Pilot σ > 0.40** → power falls sharply (0.686 at Δ=+0.15); report the MDE rather than assuming
   power.
6. **Any proposal to reduce α, the margin, the category set or the many-view exclusion to improve
   power** → refused; that is the stop condition, not a design choice.

## 7. What was not done

S-09, S-02, the +0.10 margin and the ten-category estimand are **unchanged**. No alternative
acceptance rule is proposed. No confirmatory data, image, mask or label was used. The study is
planning arithmetic under assumed distributions and σ, not a measurement of RHAN. Nothing is frozen.

## Provenance

- `rhan_atlas/evaluation/power_simulation.py` (`simulate_gate`, `simulate_lcb_coverage`,
  `_draw_differences`).
- `scripts/g5_statistical_validity.py`; `14_VALIDATION/G5_STATISTICAL_VALIDITY.json`.
- `G5_D14_POWER_CLOSURE_RESULTS.md` (earlier 500-resample study, superseded in precision).
- No commit. G5 remains NOT RUN.
