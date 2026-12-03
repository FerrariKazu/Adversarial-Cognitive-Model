# G5 Comparator Statistical Analysis — Option B Compound Criterion

**Status:** PLANNING ANALYSIS · **NO CONFIRMATORY DATA** · **NO TRAINING** · **G5 NOT RUN** ·
**S-09, S-02, +0.10 MARGIN UNCHANGED** · **NOTHING FROZEN**
**Date:** 2026-12-01
**Amendment:** ADR-016-AMD-001 (§4).
**Inputs:** `G5_STATISTICAL_VALIDITY.json`, `G5_STATISTICAL_VALIDITY_RESOLUTION.md`,
`G5_D14_POWER_CLOSURE_RESULTS.md`, `G5_COMPARATOR_DEV_BENCHMARK.json`.
**Simulation artifact:** `scratch/option_b_joint_power_results.json` (seed 20261201).

---

## 1. Compound rule as an intersection-union test

The compound acceptance rule

> LCB95(Δ₁) > +0.10  **AND**  LCB95(Δ₂) > +0.10

with Δ₁ = RHAN − prior-only and Δ₂ = RHAN − DINOv2 prototype is an **intersection-union
test (IUT)**:

- Component nulls: H₀₁: Δ₁ ≤ M, H₀₂: Δ₂ ≤ M.
- Overall null: H₀ = H₀₁ ∪ H₀₂ (union).
- Overall alternative: H₁ = H₁₁ ∩ H₁₂ (intersection — RHAN beats both).

**Type-I error control.** Under the IUT, the overall null is rejected only when *both* component
nulls are rejected. The size of the test is the supremum, over the overall null, of the rejection
probability. The least-favourable configuration occurs when one component sits at its boundary
while the other is true (or both at boundary); in that case the rejection probability equals the
component level, not the product. Therefore **testing each component at the existing one-sided
α = 0.05 controls the family-wise Type-I error at 0.05 for the all-must-pass decision, without
dividing α by two.** Alpha is not divided by two. This is an analytical property of the IUT, not
a post-hoc relaxation, and it is not a change to S-09.

**What this does not imply.** IUT size control protects the Type-I error; it says nothing about
power. Power for an intersection alternative is the probability of rejecting *both* component
nulls, which is at most the smaller marginal power and is reduced by the need for both to clear.

## 2. Joint power

Power_compound = P(reject H₀₁ AND reject H₀₂). Because both comparisons share the same sequences
and the same RHAN arm, Δ₁ and Δ₂ are positively correlated. Joint power is therefore **not** the
product of marginal powers; it depends on ρ = corr(Δ₁, Δ₂) and on the marginal distributions.

Simulation (planning illustration; see §4 for assumptions and limits):

| n (sequences) | True Δ (each) | ρ = 0.3 | 0.5 | 0.7 | 0.9 |
|---:|---:|---:|---:|---:|---:|
| 40 | 0.15 | 0.121 | 0.148 | 0.193 | 0.228 |
| 40 | 0.20 | 0.511 | 0.560 | 0.578 | 0.636 |
| 80 | 0.15 | 0.259 | 0.293 | 0.337 | 0.378 |
| 80 | 0.20 | 0.818 | 0.861 | 0.858 | 0.894 |
| 120 | 0.15 | 0.377 | 0.407 | 0.448 | 0.519 |
| 120 | 0.20 | 0.955 | 0.958 | 0.965 | 0.973 |

Marginal (single-comparator) power for reference: n=40, Δ=0.20 → 0.688; n=80, Δ=0.20 → 0.919;
n=120, Δ=0.20 → 0.986.

**Observations:**

- Joint power is materially lower than marginal power at the same n and Δ, as expected for an
  intersection alternative.
- Correlation helps modestly (ρ 0.3→0.9 raises joint power by ~0.1 at n=40, Δ=0.20) but does
  not transform adequacy.
- At a true Δ of 0.15, joint power is poor even at n=120 (~0.4–0.5). The margin M = +0.10 is
  close to the true effect, so power is sensitive.
- At a true Δ of 0.20, n ≈ 80–120 is needed to approach 0.80–0.95 joint power under these
  assumptions.

These numbers are **planning illustrations under stated assumptions**, not G5 evidence. They do
not claim adequate power. The actual marginal powers, joint power, correlation and MDE require
trained RHAN and comparator outputs on development data (S-10 pilot). Until then, power is
unresolved and no sample size is frozen.

## 3. Small-category bootstrap concern (carried forward)

From `G5_STATISTICAL_VALIDITY_RESOLUTION.md` and OD-D14-6:

- The binding category is bowl, with 7 holdout sequences (OD-D14-6 stop condition). Donut is
  also small (14 sequences in the amended audit).
- Per-category n floors: primary analysis requires ≥ 8 sequences per category for nominal-interval
  language; ≥ 10 preferred. Bowl at 7 is below the floor.
- Type-I at the boundary rises from ~0.057 at the metadata pool (min 10) to ~0.092 at n = 3 and
  ~0.087 at bowl 3 / donut 4. Coverage falls to ~0.90 at n = 3.
- Shape and heteroscedasticity add ~1 pp liberality and ~0.5–1 pp coverage loss at pool level.
- **Stop conditions (OD-D14-6):** if any primary category < 8 after audit, do not describe the
  interval as nominal; report the measured coverage shortfall and achievable MDE, or invoke
  OD-D14-6. Do not reallocate from another category, drop the category, reduce the margin or
  change α. Bowl < 8 in either population → binding category failed.

For the compound criterion, the same bootstrap concern applies to **both** Δ₁ and Δ₂, and the IUT
requires both to clear. Small-category liberality can inflate the chance that one comparator
clears spuriously, but the intersection requirement means both must clear; the binding constraint
is the weaker-powered comparison. The pilot must estimate per-comparator variance and correlation
before any sample-size claim.

## 4. Simulation assumptions and limits (important)

The joint-power table above rests on these assumptions, all of which must be replaced by measured
inputs before any claim:

- Per-sequence Δ₁ and Δ₂ drawn from a bivariate normal with equal means δ, equal sd σ = 0.30,
  and correlation ρ. Real per-sequence AP50 deltas are bounded in [−1, 1], skewed, and likely
  heteroscedastic by category; the normal approximation is a planning convenience.
- Sequences treated as independent and equally weighted. The actual S-02 estimand is
  category-balanced (two-stage mean), which weights categories equally regardless of sequence
  counts; this simulation approximates by the sequence mean and therefore **understates** the
  influence of small categories. A category-stratified bootstrap is required for the real
  calculation.
- LCB computed as the 5th percentile of B = 500 bootstrap means (the frozen S-09 value is 1,000;
  500 used here for tractability). More resamples tighten the Monte Carlo noise, not the
  systematic coverage.
- True effect assumed equal for both comparators (δ₁ = δ₂ = δ). In practice Δ₂ (vs. a stronger
  visual baseline) may be smaller than Δ₁, which would make the compound criterion harder.
- No category-level variance heterogeneity, no missing-data/exclusion rate, no design effect.
- N = 1,200 outer datasets per cell; Wilson intervals for the power estimates are not reported
  but are on the order of ±0.03.

**Conclusion of this analysis:** the compound IUT is statistically coherent (size controlled at α
without alpha division), but its power is unverified and, under plausible assumptions, demands
substantially more sequences than a single-comparator gate. No power claim is made. The next
required step is a trained-model pilot to estimate per-comparator variance, correlation and
exclusion rates, followed by a frozen power calculation under S-02/S-09 Rule A and OD-D14-6.

## 5. Assessable now vs. requires trained-model pilot

| Question | Assessable now? | Notes |
|---|---|---|
| IUT size control at α without alpha division | Yes (analytical) | §1 |
| Correlation structure of the two paired deltas as a function of shared sequences/arm | Yes (design) | Expected positive; magnitude unknown |
| Small-category bootstrap liberality and coverage floors | Yes (simulated) | bowl 7 below floor |
| Marginal power for each component | No | Needs trained RHAN + comparator outputs |
| Joint power under ρ | No (illustrated only) | Needs measured ρ and variances |
| Achievable MDE | No | Needs pilot |
| Per-category variance of Δ₁, Δ₂ | No | Needs pilot |
| Correlation estimate ρ | No | Needs pilot |
| Sample size n | No (unresolved, S-10) | Pilot first, then freeze |

## 6. Provenance

- `rhan_atlas/evaluation/power_simulation.py` (existing power tooling; not modified).
- `scripts/g5_statistical_validity.py`; `G5_STATISTICAL_VALIDITY.json`.
- `G5_D14_POWER_CLOSURE_RESULTS.md`, `G5_D14_POWER_SIMULATION_RESULTS.md`.
- `scratch/option_b_joint_power.py`, `scratch/option_b_joint_power_results.json` (planning illustration).
- No commit. No G5 execution.