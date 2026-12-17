# G4 P5 — Variance Replication Report

**Project:** RHAN-ATLAS  
**Workstream:** G4 recovery  
**Date:** 2026-12-04  
**Status:** Experimental statistical replication  
**Official G4 verdict:** FAIL (unchanged)

## 1. Design

- Population: 300 T=1 and 300 T=2 complete cases each, fresh case seeds
  (case-generation RNG `np.random.default_rng(777)`, base seed 20261204).
- Replicates: 20 independent resampling replicates per case per arm.
- Arms: P3-IID (multinomial), P3-SYS (systematic, frozen `mass_desc`),
  P3-STR (stratified). Residual optional.
- Budget: 512 particles. Paired comparisons on identical posterior option sets.
- Replicate seeds: `20261204 + 999999 + case_idx*10000 + mode_offset*1000 + rep`,
  mode_offset {multinomial:0, systematic:1, stratified:2}.
- Bootstrap: case-level cluster bootstrap (2000 draws), preserving replicate
  groupings. Particles are not treated as independent observations.

Raw results: `scratch/g4_birth_recovery/results/p5_forensic_tail_T1.json`,
`p5_forensic_tail_T2.json`.

## 2. Within-case vs between-case variance

Between-case variance dominates pooled variance because cases differ in posterior
difficulty. Within-case variance isolates pure sampling noise.

### T=1 (300 cases)

| Metric | Multinomial | Systematic | Reduction (median) | 95% CI |
|---|---|---|---|---|
| Within-case var (per-det KL) | 4.62e-5 (median) | 1.09e-7 (median) | 95.8% | 91.5–97.4% |
| Within-case var (assign KL) | 1.17e-3 (median) | 5.72e-5 (median) | 96.7% | 95.9–97.4% |
| Pooled var (per-det KL) | 0.1028 | 0.0812 | 15.8% | — |
| Pooled var (assign KL) | 1.5026 | 1.1559 | 23.1% | — |

### T=2 (300 cases)

| Metric | Multinomial | Systematic | Reduction (median) | 95% CI |
|---|---|---|---|---|
| Within-case var (per-det KL) | 4.62e-5 (median) | 1.09e-7 (median) | 99.8% | 99.3–99.9% |
| Within-case var (assign KL) | 1.84e-3 (median) | 5.60e-5 (median) | 98.0% | 97.5–98.4% |
| Pooled var (per-det KL) | 0.00356 | 0.00102 | 78.7% | — |
| Pooled var (assign KL) | 0.0356 | 0.0102 | 71.3% | — |

The pooled variance reduction reproduces the prior report (T=2 assign 71.3% vs
reported 71.2%). The within-case reduction is far larger, confirming the sampling
gain is genuine and not a between-case artifact.

## 3. Bias

Systematic resampling is unbiased for posterior means (assignment indicators,
birth/miss/clutter, continuous moments) by construction and was verified
Monte Carlo (<1e-4 bias, 500 seeds). KL retains finite-sample bias; unbiased
marginals do not imply unbiased KL. No bias correction was applied.

## 4. Threshold metrics (frozen, unchanged)

### T=1 (cap-256 official exact reference)

| Arm | per-det median | per-det p95 | per-det p99 |
|---|---|---|---|
| multinomial | 0.01105 | 0.3208 | 1.3728 |
| systematic | 0.00476 | 0.2850 | 1.2595 |
| stratified | 0.00577 | 0.2852 | 1.2598 |

Fails p95/p99 under official reference (see metric-compatibility report: cap
mismatch). Under cap-aligned reference (512), systematic: median 0.00462,
p95 0.03287, p99 0.04362 (passes).

### T=2 (cap-256 official exact reference)

| Arm | per-det median | per-det p95 | per-det p99 |
|---|---|---|---|
| multinomial | 0.00516 | 0.07191 | 0.12465 |
| systematic | 0.00072 | 0.03329 | 0.05647 |
| stratified | 0.00091 | 0.03600 | 0.06750 |

Systematic meets all three frozen thresholds (median <0.01, p95 <0.05, p99 <0.10).

Bootstrap CIs (cluster over cases, 2000 draws) for systematic T=2:
median [0.00050, 0.00119], p95 [0.02870, 0.03600], p99 [0.04471, 0.06681].

## 5. P95/P99 uncertainty

Pooled quantiles have wide cluster-bootstrap CIs (e.g., T=1 systematic p95
[0.0438, 0.6438], p99 [0.6722, 2.1125]) because a small number of difficult
cases dominate. Tail thresholds must not be treated as precisely established by
a single pooled quantile. Case-level aggregation is more stable.

## 6. Ordering sensitivity

Mass-descending ordering has the lowest mean within-case variance among 10
tested orderings (mass_asc, enumeration, reverse_enumeration, birth_count, 5
random permutations) on 60 T=1 cases × 20 reps. Medians are statistically
indistinguishable; the advantage is variance, not bias.

## 7. Missing births (secondary)

T=1: 0.000 mean missing entities all arms. T=2: multinomial 0.322, systematic
0.296, stratified 0.291. Consistent with finite-sampling expectations; no arm
eliminates missing births.

## 8. Runtime and memory

From 300-case runs: enumeration 0.21 s/case (T=2); evaluation ~1.6 s/case
including 3 arms × 20 reps. Peak RSS 699 MB (interpreter + libraries); incremental
per-case ~3 MB. Systematic resampling adds ~2.6 s total across all cases/reps
(T=2, 300 cases) vs 0.38 s multinomial.

## 9. Conclusion

Variance claim replicated: systematic resampling provides a genuine, large
within-case sampling-variance reduction (median ~96–98%) with tight bootstrap
CIs, on both T=1 and T=2, under identical posterior option sets. T=2 meets all
frozen thresholds. T=1 fails under the official (cap-256) exact reference due
to an enumeration-cap mismatch (see metric-compatibility report), not due to
sampling.

Verdict: `P5_METRIC_MISMATCH_FOUND`.
EOF
echo done