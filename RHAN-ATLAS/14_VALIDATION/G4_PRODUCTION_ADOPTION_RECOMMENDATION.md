# G4 — Production Adoption Recommendation

**Project:** RHAN-ATLAS
**Workstream:** G4 recovery / production adoption
**Date:** 2026-12-04
**Candidate:** P3-SYS

## 1. Question

Should the production assignment cap remain 64, or increase to 256 (matching the
validated G4 candidate), or to another measured value?

## 2. Evidence summary

| Cap | T=1 completeness | T=2 completeness | Incomplete tail mass (median) | Accuracy (when complete) |
|---|---|---|---|---|
| 64 | 763/1000 (76.3%) | 300/300 (100%) | 0.280 | identical |
| 256 | 922/1000 (92.2%) | 300/300 (100%) | 0.029 | identical |
| 512 | 1000/1000 (100%) | 300/300 (100%) | n/a (complete) | identical |

- Incomplete at 64: 237 cases — (2,4):82, (3,3):77, (3,4):78 — high
  combinatorial growth (86–304 valid assignments).
- Incomplete at 256: 78 cases — all (3,4) with exactly 304 valid
  assignments; cap retains 256, omitting 48 (tail mass 0.015–0.060).
- Cap 512 captures all 304 and completes every case, at ~2–4x enumeration
  time of cap 64 (still <0.05s worst case).
- When the cap captures full support, per-detection KL is identical across caps
  (median 0.00255, p95 0.02917, p99 0.03884 on the fair subset).
- T=2 is complete at all caps.

## 3. Options

### Option A — Retain cap 64
- Pros: no config/ADR change; preserves current resource limits.
- Cons: 23.7% of high-detection T=1 cases truncated with large tail mass
  (median 0.28); deviates from validated P3-SYS configuration; status
  INCOMPLETE on ~1 in 4 hard cases. **Not recommended.**

### Option B — Increase cap to 256
- Pros: matches experimentally validated G4 candidate; raises completeness
  76.3% → 92.2%; tail mass on residual incomplete cases small (≤0.06);
  all frozen thresholds pass on complete cases; modest runtime cost.
- Cons: requires ADR + config + test updates; 7.8% residual incomplete on
  (3,4) cases.

### Option C — Another measured configuration (cap 512)
- Pros: 100% completeness; modest runtime cost.
- Cons: changes the frozen G4 contract (currently 256); would require
  re-baselining G4 and a new ADR; not the validated candidate. Deferred as a
  follow-up if full completeness is required.

## 4. Recommendation

**Increase the production assignment cap from 64 to 256** (Option B), matching
the validated P3-SYS / G4 configuration, and adopt P3-SYS via the reversible
feature flag described in the integration spec.

Rationale:
1. Cap 64 is demonstrably insufficient for high-detection cases (23.7%
   incomplete, tail mass up to 0.74).
2. Cap 256 matches the candidate that passed all frozen G4 thresholds (T=1
   p99 0.04432, T=2 p99 0.05647) and raises completeness to 92.2%.
3. Accuracy is unchanged whenever the cap captures full support; the gain is
   coverage, not per-case accuracy.
4. Cap 512's full completeness is attractive but changes the frozen contract;
   it should be pursued as a separate ADR if the residual 7.8% incomplete
   (3,4) cases become operationally unacceptable.

## 5. Required follow-ups

1. ADR to change `assignment_cap` 64→256 (and work/search caps).
2. Update `verify_particle_budgets.py` (asserts 64) and affected tests.
3. Re-validate P3-SYS end-to-end at cap 256 in production harness (feature flag).
4. Track the 78 (3,4) incomplete cases; escalate to cap-512 ADR if needed.
5. Implement integration spec (`G4_P3_SYS_PRODUCTION_INTEGRATION_SPEC.md`).

## 6. Verdict

`P3_SYS_CAP256_RECOMMENDED`
EOF