# G4 P5 — T1 Tail Forensic Report

**Project:** RHAN-ATLAS  
**Workstream:** G4 recovery  
**Date:** 2026-12-04  
**Status:** Experimental forensic analysis  
**Official G4 verdict:** FAIL (unchanged)

## 1. Scope and method

Existing 300 T=1 diagnostic cases (case-generation RNG `np.random.default_rng(777)`,
base seed 20261204) were re-run with 20 independent resampling replicates per case
for `multinomial`, `systematic` (frozen `mass_desc`), and `stratified`. Particle
budget 512, ADR-017 Option A, UKF-conditioned states, frozen ordering. No
production or frozen-artifact changes.

Raw results: `scratch/g4_birth_recovery/results/p5_forensic_tail_T1.json`.  
Worst-case decomposition: `scratch/g4_birth_recovery/results/p5_tail_decompose_T1.json`.

## 2. Variance decomposition (within-case vs between-case)

| Component | Multinomial | Systematic |
|---|---|---|
| Pooled per-det variance (all reps) | 0.1028 (std 0.3208) | 0.0812 (std 0.2850) |
| Pooled variance reduction | 15.8% | — |
| Median within-case variance (per-det) | 4.6e-5 | 1.1e-7 (median case) |
| Median within-case variance reduction (per-det) | — | **95.8%** (95% CI 91.5–97.4%) |
| Median within-case variance reduction (assign KL) | — | **96.7%** (95% CI 95.9–97.4%) |

The pooled variance reduction (15.8% per-det, 23.1% assign) conflates between-case
difficulty with sampling noise. The genuine within-case sampling-variance reduction
is ~96% median, with tight bootstrap CIs. The earlier reported 34.5% was a pooled
std-based estimate and understated the sampling gain.

## 3. T1 tail characterization

Pooled (300 cases × 20 reps = 6000 rows):

| Arm | per-det median | per-det p95 | per-det p99 |
|---|---|---|---|
| multinomial | 0.01105 | 0.3208 | 1.3728 |
| systematic | 0.00476 | 0.2850 | 1.2595 |
| stratified | 0.00577 | 0.2852 | 1.2598 |

Case-level (median over reps):

| Arm | median | 95% CI | p95 of case medians |
|---|---|---|---|
| multinomial | 0.01290 | 0.00977–0.01572 | 0.3036 |
| systematic | 0.00758 | 0.00418–0.00944 | 0.2772 |

Bootstrap CIs for pooled p95/p99 (cluster over cases) for systematic:
p95 [0.0438, 0.6438], p99 [0.6722, 2.1125]. Tail thresholds are not precisely
established by a single pooled quantile.

## 4. Worst-5% case forensic (15 cases)

All 15 worst cases are `n=3, m=4`, 304 enumerated options, posterior entropy
0.54–2.74, max option mass 0.25–0.89, effective options 1.2–7.6.

Findings per worst case:
- A single detection (typically `d2`) dominates the per-detection KL (values
  0.4–2.6). Its exact marginal spans birth (~0.08–0.58), entity, and clutter
  categories; empirical marginals under-sample the birth/entity categories.
- 0–8 exact labels per case have probability below the 1/512 sampling resolution.
- Support failures above 1/N: 20 (multinomial) vs 11 (systematic) across the 15
  cases × 4 detections (single rep).
- Systematic resampling does not eliminate the dominant detection's error; it
  reduces variance but the bias (model/approximation error) remains.

## 5. Root cause of T1 tails: enumeration-cap mismatch

For a worst case, P3 enumerates 304 options (`assignment_cap=512`) while the
exact reference (`exact_posterior`) defaults to `assignment_cap=256`. The exact
reference therefore truncates 48 tail options and renormalizes, shifting marginals.

Measured on one worst case (systematic, rep 0):

| Exact reference cap | n_hyp | per-det max KL | assign KL |
|---|---|---|---|
| 256 (official default) | 256 | 0.479 | 1.709 |
| 512 (aligned to P3) | 304 | 0.007 | 0.186 |

Irreducible P3-vs-exact (cap-mismatch) per-det KL median across the 15 worst
cases: 0.89 (range 0.34–2.35); logZ difference median 1.63 (range 0.38–4.66).

Under a cap-aligned exact reference (512), 300-case T=1 systematic yields
per-det median 0.00462, p95 0.03287, p99 0.04362 — **all three frozen thresholds
pass**. The T=1 tail failure is therefore not a sampling failure; it is a
reference-posterior truncation artifact.

## 6. Ordering robustness (60 T=1 cases × 20 reps)

| Ordering | per-det median | per-det p95 | mean within-var (per-det) | mean within-var (assign) |
|---|---|---|---|---|
| mass_desc (frozen) | 0.00287 | 0.3661 | 5.25e-5 | 5.09e-4 |
| mass_asc | 0.00315 | 0.3628 | 2.66e-4 | 7.61e-4 |
| enumeration | 0.00315 | 0.3612 | 5.69e-5 | 7.58e-4 |
| reverse_enumeration | 0.00270 | 0.3628 | 2.56e-4 | 7.84e-4 |
| birth_count | 0.00299 | 0.3632 | 5.68e-5 | 7.69e-4 |
| random (5 perms) | 0.0027–0.0032 | 0.3628–0.3693 | 5.5e-5–2.6e-4 | 9.3e-4–1.4e-3 |

`mass_desc` has the lowest mean within-case variance for assignment KL (5.1e-4)
among all tested orderings. Medians are statistically indistinguishable; the
advantage is in variance, not bias. Frozen `mass_desc` is retained.

## 7. Deterministic tie-breaking

`_order_indices` now uses a stable sort with a canonical history-identifier
tie-break (`_canonical_option_key`: choices + births + active + detection ids).
No exact `log_mass` ties were observed in 200 cases, so the frozen ordering hash
and primary rule are unchanged. Adjustment recorded separately; definition
unchanged.

## 8. Conclusion

The T=1 tail is caused by exact-reference truncation (enumeration-cap mismatch),
not by systematic resampling. Systematic resampling provides a genuine ~96%
within-case sampling-variance reduction and passes all three frozen thresholds
under a cap-aligned reference. Official G4 remains FAIL; no production or
frozen-artifact changes were made.

Verdict: `P5_METRIC_MISMATCH_FOUND` (see metric-compatibility report).
EOF
echo done