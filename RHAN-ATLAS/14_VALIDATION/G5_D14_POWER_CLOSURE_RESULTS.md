# G5 D-14 — Statistical Closure: Bootstrap Gate Power, Type-I and Reliability

**Status:** PLANNING EVIDENCE ONLY · **NOT G5 EVIDENCE** · **NOTHING FROZEN** ·
**No confirmatory data · No holdout access · No training · No threshold changed**
**Date:** 2026-11-29
**Decisions applied:** S-02 estimand, S-09 Rule A, D-02 margin **M = +0.10 (unchanged)**,
α = 0.05 one-sided, target power 0.80, design effect 1.0 (category stratification is the design).
**Reproduction:** `PYTHONPATH=. python scripts/g5_power_closure.py` →
`14_VALIDATION/G5_D14_POWER_CLOSURE.json`.
**Seed:** 20261129. **Resamples per replicate:** 500. **Outer datasets:** 3,000 for the boundary
type-I runs, 1,000 for power/allocation/reliability runs.

---

## 1. What was run

The Monte Carlo study performs the **actual S-02/S-09 procedure**, not the normal approximation:
per-category paired differences are drawn, resampled independently within each category, and the
two-stage category-balanced paired difference is recomputed in every replicate; the 5th percentile
is the one-sided 95% lower bound, and the gate passes iff `LCB > 0.10`. At `Δ_true = M` the
rejection rate *is* the type-I error at the acceptance boundary.

Wilson 95% intervals are reported for every rate, so a 0.061 estimate with a tight interval is not
confused with 0.050.

---

## 2. Type-I error at the +0.10 boundary

| Allocation | Σ n | Rejection rate at Δ=+0.10 | Wilson 95% CI | Normal approx |
|---|---:|---:|---|---:|
| Metadata pool 30/40/30/10/38/40/18/40/30/40 | 316 | **0.0610** | [0.0530, 0.0701] | 0.0500 |
| Balanced n = 10 per category | 100 | 0.0633 | [0.0552, 0.0726] | 0.0500 |
| Balanced n = 6 per category | 60 | 0.0697 | [0.0611, 0.0793] | 0.0500 |
| Balanced n = 4 per category | 40 | 0.0850 | [0.0755, 0.0955] | 0.0500 |
| Balanced n = 3 per category | 30 | **0.1003** | [0.0901, 0.1116] | 0.0500 |
| Highly unequal (bowl 3, donut 4) | 295 | 0.0963 | [0.0863, 0.1074] | 0.0500 |

**Finding.** The percentile bootstrap gate is **liberal at the boundary**: about 6.1 % rejection at
the metadata pool instead of the nominal 5 %, and about 10 % when a category has only 3 sequences.
This is a property of the percentile interval at small per-category n, not of the margin. It is
recorded as a known operating characteristic; **α, the margin, the estimand and the category set are
not changed** to make it look nominal.

## 3. Power against the actual bootstrap gate

Metadata pool (316 sequences), margin +0.10:

| Δ_true | σ = 0.20 | σ = 0.30 | σ = 0.40 |
|---|---:|---:|---:|
| +0.12 | 0.487 [0.456, 0.518] | **0.320 [0.292, 0.350]** | 0.242 [0.217, 0.270] |
| +0.15 | 0.988 [0.979, 0.993] | **0.869 [0.847, 0.889]** | 0.686 [0.657, 0.714] |
| +0.20 | 1.000 [0.996, 1.000] | **1.000 [0.996, 1.000]** | 0.994 [0.987, 0.997] |

- At σ = 0.30 the available design is adequately powered for **Δ ≈ +0.15 and above**, and badly
  under-powered for **Δ ≈ +0.12** (0.320). With no admissible n can a +0.12 effect be rescued from
  this pool — the stop condition (OD-D14-6) is the honest outcome there, not a tuning problem.
- The earlier normal-approximation figures (0.286 / 0.854 / 0.9999 at σ = 0.30) are close but **not
  an upper bound**: simulated power is 1.5–3.4 pp *higher* at σ = 0.30–0.40 and up to 0.4 pp *lower*
  at σ = 0.20. The "normal approximation is an upper bound" claim in the D-14 amendment is
  **withdrawn**; it is a comparator with a small, sign-changing error.

## 4. Category-specific variance

Δ = +0.15, metadata allocation:

| Variance model | Power | Wilson 95% CI |
|---|---:|---|
| Homogeneous σ = 0.30 | 0.864 | [0.841, 0.884] |
| Bowl σ = 0.45, donut σ = 0.40, others σ = 0.28 | **0.768** | [0.741, 0.793] |

**Finding.** Heteroscedasticity concentrated in the two smallest categories costs about 10 pp of
power. The per-category σ estimate from the development pilot therefore matters as much as the
pooled σ; planning must use the per-category vector, as S-10 and OD-D14-5 require.

## 5. Highly unequal allocation

Δ = +0.15, σ = 0.30:

| Allocation | Σ n | Power | Wilson 95% CI |
|---|---:|---:|---|
| Metadata pool | 316 | 0.865 | [0.842, 0.885] |
| Bowl 3, donut 4, others at metadata counts | 295 | **0.665** | [0.635, 0.694] |

**Finding.** Unequal allocation is not automatically a power gain. The metadata allocation is
strong because every category is represented; shrinking the binding categories to 3–4 destroys
20 pp of power through the `1/n_i` term. OD-D14-5 permits unequal counts but does not license
starving the smallest categories. Practical rule for H-7: keep every category at or above the
smallest count that preserves the interval's operating characteristics (see §6).

## 6. Bootstrap reliability at small per-category n

One-sided 95 % LCB coverage of the true category-balanced mean (nominal 0.95), Δ = +0.20, σ = 0.30:

| Per-category n | Empirical LCB coverage | Wilson 95% CI | Degenerate replicates |
|---:|---:|---|---:|
| 3 | **0.903** | [0.883, 0.920] | 0 % |
| 4 | 0.929 | [0.911, 0.943] | 0 % |
| 5 | 0.914 | [0.895, 0.930] | 0 % |
| 6 | 0.927 | [0.909, 0.942] | 0 % |
| 10 | **0.951** | [0.936, 0.963] | 0 % |

**Finding.** n = 3 gives **no degenerate bootstrap** (the replicate distribution is not collapsed),
so it is a defensible *support* minimum — but its interval under-covers (0.903). Nominal coverage is
reached at **n ≈ 10 per category**. This is consistent with the type-I inflation at n = 3–4 in §2
and is the quantitative basis for the earlier "n ≥ 3 defensible, n ≥ 4 comfortable" statement being
**weakened to a support claim only**: reliability, not mere support, needs about 10 per category.

## 7. Consequences for H-0 / H-7 (recorded, not decided here)

1. **Bowl's 10 free sequences are exactly at the reliability threshold.** Any near-duplicate
   exclusion in bowl pushes its interval coverage below nominal and its type-I above 0.07, and
   reduces overall power. This is a pre-audit planning fact, not a reason to loosen a threshold.
2. **A per-category n of 3 is not a licence to plan at 3.** OD-D14-5 permits unequal counts; this
   study shows the binding categories must stay near 10 for the interval to behave nominally.
3. **The +0.12 region is a stop-condition region.** With σ ≈ 0.30 the pool cannot power it, and no
   allocation change fixes that.
4. **Neither α, the margin, the estimand, the category set, nor the many-view exclusion is changed**
   by this study. The observed liberal type-I and the n ≈ 10 coverage requirement are recorded as
   operating characteristics for the preregistration.

## 8. Limitations stated, not hidden

- The simulation assumes independent normal per-sequence paired differences within category. Real
  AP50 differences are bounded and may be skewed; the pilot must re-estimate sigma and shape.
- Design effect is fixed at 1.0 because category stratification is the design; within-category
  clustering is not modelled and would inflate variance if present.
- The planning bootstrap batches draws per category (distributionally identical, different RNG
  order from the frozen confirmatory evaluator). It is not a gate value.
- No confirmatory data, no images, no masks, no labels, no model output were used. These are
  planning numbers on assumed effects, not measurements of RHAN.
- 3,000 outer datasets give a type-I standard error of about 0.004; the intervals above are the
  honest precision, and no figure is quoted beyond them.

## Provenance

- `rhan_atlas/evaluation/power_simulation.py` (`simulate_gate`, `simulate_lcb_reliability`,
  `normal_approximation_power`, `bootstrap_lcb_vectorized`).
- `scripts/g5_power_closure.py`; `14_VALIDATION/G5_D14_POWER_CLOSURE.json`.
- `G5_D14_POWER_SIMULATION_RESULTS.md` (earlier 300-dataset run, superseded in precision here but
  retained as history); `G5_D14_DESIGN_AMENDMENT.md` §C.
- No commit. G5 remains NOT RUN.
