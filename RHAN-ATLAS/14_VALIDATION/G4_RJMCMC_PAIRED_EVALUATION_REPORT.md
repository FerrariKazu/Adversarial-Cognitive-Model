# G4 — RJMCMC Paired Evaluation Report

**Date:** 2026-12-04  
**Official G4 verdict:** FAIL (unchanged)

## Configuration
- Cases: 100 matched T=2 cases.
- Particles: 512.
- Seed: 20260427.
- Case sizes: n,m ∈ {1,2}.
- Reference: `exact_posterior`.
- Arms: P0, P3, P3R (P3 + 3 RJMCMC sweeps).

## Results
| Metric | P0 median | P3 median | P3R median | P3 p95 | P3R p95 |
|---|---:|---:|---:|---:|---:|
| per-det KL | 0.0710 | 0.00577 | 0.00434 | 0.0575 | 0.0473 |
| assign KL | 0.186 | 0.0743 | 0.0675 | 0.667 | 0.610 |
| cont error | 0.0922 | 0.0512 | 0.0571 | 1.000 | 1.000 |
| missing entities total | 44 | 37 | 33 | - | - |
| entity coverage mean | 0.854 | 0.874 | 0.888 | - | - |
| assignment-history coverage mean | 0.310 | 0.335 | 0.348 | - | - |

## Paired comparisons (P3 → P3R)
- per-det KL median improvement: `0.000338`, bootstrap 95% CI `[-3.37e-5, 1.51e-3]`; 52% of cases improved.
- assign KL median improvement: `0.00422`, bootstrap 95% CI `[2.55e-4, 2.37e-2]`; 60% of cases improved.
- missing entities: 4 fewer total; 6% of cases improved.
- assignment-history coverage: +0.0128 mean; 49% of cases improved.

## Interpretation
RJMCMC provides a small, statistically significant improvement in assignment KL and a modest reduction in missing births, but the per-detection improvement is not statistically significant on 100 cases. The p95 per-detection value drops below the 0.05 threshold on this 100-case set, but this must be confirmed on a larger run before any G4 conclusion.

## Missing-birth analysis
Observed missing births (0.33/case) match the i.i.d. finite-sample expectation (0.344/case). Thus absent low-mass births are expected sampling behavior, not an algorithmic defect.

## Runtime
- 100 cases: 272.5 s total, ~2.7 s/case.
- Extrapolated 1100 cases: ~50 min for all three arms.

## Recommendation
- Expand to 1100 matched cases if a G4-relevant claim is desired.
- Complete the P2 target (deaths and factors) before enabling production MH.
- Consider stratification for guaranteed low-mass support.

## Final verdict
`RJMCMC_ADDS_VALUE` (modest, assignment-KL-focused, not G4-ready)