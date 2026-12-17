# G5 H-7 Statistical Decision Package

**Status:** DECISION PACKAGE · OWNER DECISION REQUIRED · NO H-7 FREEZE · NO H-8

**Correction (2026-12-06, owner decision: holdout sealed):** The 20-sequence-pilot figures "~23% power / MDE 0.1566" cited in this document are superseded. Current estimate at holdout composition: SE ≈ 0.019, power ~67% at true Δ2 = 0.14, ~80% at 0.148. The 23%/0.1566 figures remain as historical 20-seq-pilot arithmetic; do not use them for current planning. Development result labelled EXPLORATORY (Δ2 0.144–0.148, LCB ≈ 0.099), not a confirmatory negative.

## Decision table

| Question | Expand population (Path A) | Proceed with 316 (Path B) |
|---|---|---|
| Independent sample availability | Requires acquiring ~1390-2354 new independent CO3D sequences; not currently available | 316 holdout sequences already reserved/sealed |
| Required additional sequences | ~1074-2038 beyond 316 (or ~1390-2354 total) | 0 |
| Estimated power (Δ2) | ~0.80 (if variance matches pilot) | ~0.23 |
| MDE (Δ2) | +0.10 (margin) achievable | +0.1566 |
| Data acquisition requirements | Authorization, near-duplicate audit, exposure ledger, custodian reservation, sealing, manifest | None additional |
| Time/resource implications | High (months, annotation, feature extraction) | Low |
| Risk of inconclusive G5 result | Low (if variance holds) | High for condition 2 |
| H-7 feasibility | Feasible after population acquired | Feasible now with unresolved MDE recorded |

## Recommendation (per review)

Expand the development pilot first (1017 sequences available, 140 used) to narrow Δ2 and σ estimates, then choose Path A or B. This is cheap, doesn't touch the holdout, and makes A-vs-B a real choice. If proceeding with 316, preregister that an inconclusive condition 2 will be reported as underpowered with the MDE, not as RHAN failing. Do not lower the +0.10 margin.

## Ordered decisions (per review)

1. Sample-size path and design effect (expand dev pilot first, then choose A/B).
2. LCB method (bootstrap primary + stratified-t secondary).
3. Calibration scope (decouple from G5; choose B if calibration target needed).
4. Fix artifacts and fill hashes (mechanical).
5. H-7 freeze (owner action).
6. H-8 trigger (owner action; G4 cert and R4f-C1 on separate tracks).

## Owner decision required

Approve expansion-first approach. Do not freeze H-7 until decisions 1–4 complete.
