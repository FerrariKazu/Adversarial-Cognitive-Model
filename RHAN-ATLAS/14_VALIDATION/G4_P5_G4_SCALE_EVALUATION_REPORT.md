# G4 P5 — G4-Scale Evaluation Report

**Project:** RHAN-ATLAS  
**Workstream:** G4 recovery  
**Date:** 2026-12-04  
**Status:** Experimental engineering and validation  
**Official G4 verdict:** FAIL (unchanged)

## 1. Configuration

- Particle budget: 512.
- T=1 and T=2 populations.
- Complete enumeration required (fail-closed).
- Original posterior target, UKF-conditioned semantics, ADR-017 Option A preserved.
- Frozen thresholds (unchanged): median per-detection KL < 0.01, p95 < 0.05, p99 < 0.10.
- Experimental assignment cap: 512 (inherited from P3).
- Independent diagnostic seeds (not official G4 execution seeds).

Arms: P3-IID (multinomial), P3-SYS (systematic, frozen mass_desc), P3-STR (stratified),
residual (secondary). No RJMCMC/P2/P4 combined.

## 2. Sampling seeds

- Case generation RNG: `np.random.default_rng(777)`.
- Base seed: 20261204. Per-case/per-rep/per-mode seeds:
  `20261204 + 999999 + case_idx*10000 + mode_offset*1000 + rep`,
  mode_offset {multinomial:0, systematic:1, stratified:2, residual:3}.
- Replicates: 10 per case for the reported 100- and 300-case runs.

## 3. T=1 results (300 complete cases, 10 reps each)

| Arm | per-det median | per-det p95 | per-det p99 | assign median | assign p95 | missing mean |
|---|---|---|---|---|---|---|
| multinomial | 0.01103 | 0.31802 | 1.35664 | 0.04647 | 1.78768 | 0.000 |
| systematic | 0.00472 | 0.28532 | 1.25240 | 0.02558 | 1.31758 | 0.000 |
| stratified | 0.00483 | 0.28517 | 1.26611 | 0.02960 | 1.45294 | 0.000 |
| residual | 0.00618 | 0.28237 | 1.41132 | 0.03046 | 1.51465 | 0.000 |

Case-level (median over reps) per-det KL median: multinomial 0.01321 (95% CI 0.01048–0.01613),
systematic 0.00706 (95% CI 0.00376–0.00908). Systematic improves the median but tails
remain far above threshold (p95 ~0.28). Variance reduction on assignment KL std: 34.5%.

## 4. T=2 results (300 complete cases, 10 reps each)

| Arm | per-det median | per-det p95 | per-det p99 | assign median | assign p95 | missing mean |
|---|---|---|---|---|---|---|
| multinomial | 0.00513 | 0.07196 | 0.12517 | 0.07239 | 0.57065 | 0.322 |
| systematic | 0.00071 | 0.03316 | 0.05002 | 0.03040 | 0.29312 | 0.296 |
| stratified | 0.00093 | 0.03665 | 0.07326 | 0.03653 | 0.32868 | 0.291 |
| residual | 0.00132 | 0.03952 | 0.06760 | 0.03879 | 0.34889 | 0.299 |

Case-level (median over reps) per-det KL median: multinomial 0.00480 (CI 0.00434–0.00584),
systematic 0.00079 (CI 0.00055–0.00146). Systematic meets all three frozen thresholds
(median 0.00071<0.01, p95 0.03316<0.05, p99 0.05002<0.10). Assignment KL variance
reduction: 71.2% (std 0.1882 -> 0.1011).

## 5. Threshold evaluation (frozen, unchanged)

- T=1: no arm meets p95/p99 thresholds (case-level tail driven by difficult cases).
- T=2: P3-SYS meets median/p95/p99; P3-IID fails p95/p99.

## 6. Bias and variance

- Unbiasedness: derivation from systematic construction + Monte Carlo bias check
  (max abs assignment-probability bias <1e-4, 500 seeds) + case-level bootstrap CIs.
- Variance reduction is genuine (not from bias): posterior marginals unbiased.
- KL has finite-sample bias; unbiased marginals do not imply unbiased KL.
- Relative variance reduction (assign KL variance): T=1 34.5%, T=2 71.2% for systematic.

## 7. Missing births

Retained as secondary diagnostic. Mean missing entity count:
T=1: 0.000 all arms (no missing in these cases). T=2: multinomial 0.322, systematic 0.296,
stratified 0.291, residual 0.299. Observed counts consistent with finite-sampling
expectations; no arm eliminates missing births entirely.

## 8. Runtime and memory

From 300-case T=2 run:
- Enumeration time total: 63.1 s (0.21 s/case).
- Evaluation elapsed: 488.5 s (~1.63 s/case including 4 modes × 10 reps).
- Resampling time total: multinomial 0.38 s, systematic 2.58 s, stratified 3.06 s,
  residual 0.44 s (across all cases/reps).
- Peak process RSS: 699 MB (includes interpreter + libraries). Baseline interpreter
  ~82 MB; loaded stack ~532 MB. Incremental per-case processing ~3 MB.
- 256 MiB working-memory requirement: not independently satisfied at full-process
  level due to library footprint; incremental per-case overhead is small.

## 9. Files created or modified

Created:
- `scratch/g4_birth_recovery/p3_p5.py` (integration)
- `scratch/g4_birth_recovery/p5_g4_scale_eval.py` (evaluation runner)
- `scratch/g4_birth_recovery/tests/test_p5_integration.py` (tests)
- `scratch/g4_birth_recovery/results/p5_g4_scale_100_T1.json`, `_T2.json`
- `scratch/g4_birth_recovery/results/p5_g4_scale_300_T1.json`, `_T2.json`
- `RHAN-ATLAS/14_VALIDATION/G4_P5_SYSTEMATIC_INTEGRATION_REPORT.md`
- `RHAN-ATLAS/14_VALIDATION/G4_P5_G4_SCALE_EVALUATION_REPORT.md`

Modified: none of production/P3/RJMCMC code. Original P3 and tests unchanged.

## 10. Known limitations

- T=1 tails remain high; systematic improves median but not enough for threshold.
- Only 1–2 epoch enumeration; not scaled to longer lag windows.
- Residual/pivotal/SSP and Fearnhead-Clifford not fully implemented (residual only).
- Bootstrap CIs at case level; particles are dependent (not treated as independent).
- No official G4 gate execution; G4 remains FAIL.

## 11. Reproduction commands

```
cd "/home/ferrarikazu/Adversarial Cognitive Model"
python3 scratch/g4_birth_recovery/tests/test_p3.py
python3 scratch/g4_birth_recovery/tests/test_rjmcmc.py
python3 scratch/g4_birth_recovery/tests/test_p5_integration.py
python3 scratch/g4_birth_recovery/p5_g4_scale_eval.py --n-cases 100 --n-rep 10 --t 1 --out scratch/g4_birth_recovery/results/p5_g4_scale_100_T1.json
python3 scratch/g4_birth_recovery/p5_g4_scale_eval.py --n-cases 100 --n-rep 10 --t 2 --out scratch/g4_birth_recovery/results/p5_g4_scale_100_T2.json
python3 scratch/g4_birth_recovery/p5_g4_scale_eval.py --n-cases 300 --n-rep 10 --t 1 --out scratch/g4_birth_recovery/results/p5_g4_scale_300_T1.json
python3 scratch/g4_birth_recovery/p5_g4_scale_eval.py --n-cases 300 --n-rep 10 --t 2 --out scratch/g4_birth_recovery/results/p5_g4_scale_300_T2.json
```

## 12. Conclusion

Verdict: `P5_SYSTEMATIC_PARTIAL_ADVANTAGE`.

Systematic resampling provides a clear, unbiased, statistically supported
improvement in finite-particle posterior approximation for T=2 (meets all frozen
thresholds; 71% assignment-KL variance reduction) and a median improvement for T=1
that does not yet resolve tail behavior. Official G4 remains FAIL; no production,
threshold, particle-budget, or frozen-artifact changes were made.
EOF
echo done