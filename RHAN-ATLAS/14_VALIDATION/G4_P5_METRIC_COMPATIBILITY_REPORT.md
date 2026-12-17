# G4 P5 — Metric Compatibility Report

**Project:** RHAN-ATLAS  
**Workstream:** G4 recovery  
**Date:** 2026-12-04  
**Status:** Experimental metric audit  
**Official G4 verdict:** FAIL (unchanged)

## 1. Comparison of P5 evaluator vs official G4 evaluator

| Dimension | P5 evaluator (`p3_p5._metrics` / `g4_flrbpf_kl`) | Official G4 evaluator (`g4_flrbpf_kl.py`) | Match? |
|---|---|---|---|
| Per-detection KL definition | `kl_exact_filter` (EPS 1e-12, renormalize) | same | Yes |
| Assignment marginal construction | `empirical_assignment_distribution` (canonical history) | same | Yes |
| Reference posterior | `exact_posterior` (Kalman) | same | **Partial (cap)** |
| Normalization | logZ via `_logsumexp`; exact via `_logsumexp` | same | Yes |
| Treatment of zero probabilities | EPS 1e-12 floor both | same | Yes |
| Detection aggregation | max over detections/epochs | max over detections/epochs | Yes |
| Case aggregation | pooled over reps (also case-level reported) | per case (single run) | Partial |
| Quantile calculation | `np.percentile` (linear) | `np.percentile` (linear) | Yes |
| T=1/T=2 semantics | 1 or 2 epochs, same make_case | same | Yes |

## 2. Discrepancy 1 — Enumeration cap (critical)

- P3 enumeration (`p3_block._eval_epoch`) calls `enumerate_assignments(..., assignment_cap=512)`.
- Exact reference (`exact_posterior`) defaults to `assignment_cap=256`.
- Official production filter uses `assignment_cap=256`.

For cases with more than 256 feasible assignments (e.g., n=3,m=4 → 304 options),
the exact reference truncates the tail and renormalizes, shifting marginals. This
inflates P3's measured KL even though P3's posterior is more complete.

Measured on a representative worst case (systematic, rep 0):

| Exact reference cap | n_hyp | per-det max KL | assign KL |
|---|---|---|---|
| 256 (official default) | 256 | 0.479 | 1.709 |
| 512 (aligned to P3) | 304 | 0.007 | 0.186 |

Impact on T=1 (300 cases, systematic, rep 0, cap-aligned 512 exact reference):
per-det median 0.00462, p95 0.03287, p99 0.04362 — all three frozen thresholds
pass. Under the official cap-256 reference, the same runs give p95 0.2850.

Conclusion: the T=1 tail failure is a reference-posterior truncation artifact,
not a sampling failure. This is a metric/contract discrepancy that must be
resolved (align caps or re-baseline) before P3 can be claimed as a G4 candidate
under the official contract.

## 3. Discrepancy 2 — Case vs replicate aggregation

P5 runs 20 replicates per case and reports both pooled (all reps) and case-level
(median over reps) aggregates. The official G4 gate aggregates per case (single
run). For threshold comparison, the case-level aggregate is the appropriate
counterpart. P5 reports both; pooled quantiles are optimistic/pessimistic
depending on variance and are not directly comparable to official single-run
quantiles.

## 4. Discrepancies not found

- KL definition, EPS, renormalization: identical.
- Empirical detection/assignment marginals: identical canonicalization.
- Normalization and partition: identical logsumexp.
- Zero-probability handling: identical EPS floor.
- Detection aggregation (max) and quantile (linear percentile): identical.
- T=1/T=2 case generation semantics: identical (`make_case`).

## 5. Deterministic ordering verification

`np.argsort(-log_mass)` (original) is not guaranteed stable across environments
for ties. Implemented deterministic tie-break in isolated code using a canonical
history identifier (`_canonical_option_key`: choices, births, active entities,
detection ids). No exact `log_mass` ties observed in 200 cases, so the frozen
`mass_desc` rule and its representative hash are unchanged. Adjustment recorded
separately.

## 6. Recommendation

1. Align enumeration caps before claiming threshold compatibility: either run P3
   at cap 256 (matching production/exact) or evaluate exact reference at cap 512.
   The current mixed configuration (P3 512, exact 256) is not comparable.
2. For G4 gate claims, use case-level aggregation (median over replicates) to
   match official per-case semantics.
3. Preserve frozen thresholds and particle budget; no threshold or budget changes
   were made in this work.

## 7. Conclusion

Metric definitions match except for the enumeration-cap truncation of the
reference posterior, which is material. Until caps are aligned, P5 results do
not establish official G4 threshold compatibility despite genuine sampling gains.

Verdict: `P5_METRIC_MISMATCH_FOUND`.
EOF
echo done