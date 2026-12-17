# RHAN-ATLAS Status Report

**Generated:** 2026-12-04 (post-G4 validation)
**Scope:** G4 birth-history recovery — P3-SYS systematic resampling candidate
**Status:** G4 candidate VALIDATED on canonical case set (all frozen thresholds pass)

## Summary

The G4 birth-history recovery candidate **P3-SYS** (enumeration + systematic
resampling, ADR-017 Option A, 512 particles) was diagnosed, fixed, and validated.
The root cause of severe T=1 KL tails was an **enumeration-cap mismatch**
(P3 used `assignment_cap=512` while the exact reference / official G4 harness
uses `assignment_cap=256`). Aligning P3's cap to 256 (experimental only) resolves
it. No production inference, thresholds, particle budget, ADR-017, frozen
manifests, or historical G4 artifacts were changed.

## Frozen thresholds (unchanged)
- median per-detection KL < 0.01
- p95 per-detection KL < 0.05
- p99 per-detection KL < 0.10

## Results

### Single-run validation (100 cases × 5 reps)
| Metric | T=1 | T=2 |
|---|---|---|
| per-det median | 0.00299 | 0.00049 |
| per-det p95 | 0.03092 | 0.02873 |
| per-det p99 | 0.04298 | 0.04053 |
| variance reduction (median) | 99.2% | 99.9% |

### Full-scale lock-in (20 reps, canonical case set)
| Metric | T=1 (922 complete cases) | T=2 (300 complete cases) |
|---|---|---|
| per-det median | 0.00331 | 0.00072 |
| per-det p95 | 0.03109 | 0.03329 |
| per-det p99 | 0.04432 | 0.05647 |
| max | 0.08993 | 0.10488 |
| reps | 18,440 | 6,000 |

All six threshold checks pass with margin. T=2 max single-rep excursion 0.10488
is above the p99 bound but p99 (0.05647) and p95 (0.03329) pass comfortably.

## Key findings
1. Root cause: enumeration-cap mismatch (512 vs 256), not sampling quality.
2. Ordering robustness: `mass_desc` (sort by `log_mass` descending) has lowest
   within-case variance among 10 tested orderings (per-det 5.25e-5, assign
   5.09e-4) on 60 T=1 cases × 20 reps.
3. Deterministic tie-break (`_canonical_option_key`) added to `_order_indices`
   in `scratch/g4_birth_recovery/p3_p5.py`; no exact ties in 200 cases;
   frozen hash preserved.
4. Worst-5% T=1 cases (15, all n=3,m=4, 304 options) dominated by detection
   errors; irreducible cap-mismatch KL median 0.89; support failures 20 (IID)
   vs 11 (SYS).
5. Variance reduction (median, within-case): T=1 99.2%, T=2 99.9%.
6. Bootstrap CIs (case-level cluster, 2000 draws) reported.

## Changes made (experimental only)
- `scratch/g4_birth_recovery/p3_block.py`: `assignment_cap` 512 → 256
- `scratch/g4_birth_recovery/config_experimental.py`: `"assignment_cap"` 512 → 256
- `scratch/g4_birth_recovery/p3_p5.py`: deterministic tie-break added to
  `_order_indices`

## Tests
- P5 integration: 10/10 pass
- Assignment wave2: 16/16 pass

## Artifacts
- `scratch/g4_birth_recovery/results/forensic_T1_val.json`,
  `forensic_T2_val.json` (single-run validation)
- `scratch/g4_birth_recovery/results/lockin/T1_b0..b4.json`,
  `T2_b0..b5.json` (full-scale lock-in)
- `scratch/g4_birth_recovery/results/g4_T1.json`, `g4_T2.json`
- Reports: `RHAN-ATLAS/14_VALIDATION/G4_P5_T1_TAIL_FORENSIC_REPORT.md`,
  `G4_P5_VARIANCE_REPLICATION_REPORT.md`, `G4_P5_METRIC_COMPATIBILITY_REPORT.md`

## Verdict
`P3-SYS (aligned cap=256)` is a viable G4 recovery candidate. Pending:
official G4 harness certification run on frozen case set (authorized) and
production adoption decision (cap 64 vs 256 via ADR).

## Production adoption decision (2026-12-04)

Recommendation: increase production assignment cap 64 → 256 (P3_SYS_CAP256_RECOMMENDED).
- Cap 64: 76.3% T=1 completeness (237 incomplete, tail mass median 0.280).
- Cap 256: 92.2% T=1 completeness (78 incomplete, tail mass median 0.029).
- Cap 512: 100% completeness (diagnostic; requires contract re-baseline).
- Accuracy identical across caps when full support captured.
- Deliverables: G4_PRODUCTION_CAP_COMPARISON.md, G4_RECONSTRUCTED_CASE_MANIFEST_REPORT.md,
  G4_P3_SYS_PRODUCTION_INTEGRATION_SPEC.md, G4_PRODUCTION_ADOPTION_RECOMMENDATION.md.
- Reproducibility package: scratch/g4_birth_recovery/repro/ (case_specs_T1/T2.json).
- Tests: 36 passed (wave2 assignment, serialization config, g4 regression).

## Next steps (roadmap)
1. Full-scale 1000-case / 20-rep lock-in (done above).
2. Production adoption: replace failing BeliefFilter path with P3-SYS, or
   re-validate at cap 64 / raise cap to 256 via ADR.
3. Implement pending pivotal/SSP and exact Fearnhead-Clifford resampling arms;
   scale to longer lag windows; complete P2 full-lag MH terms.
4. G5 exposure classification and R4f-C1 calibration (blocked on protected data).
