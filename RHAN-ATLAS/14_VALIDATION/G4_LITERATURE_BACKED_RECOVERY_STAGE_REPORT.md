# G4 — Literature-Backed Recovery: Stage Report

**Date:** 2026-12-04  
**Official G4 verdict:** FAIL (unchanged)

## Stage 1 — RBMCDA conditioning (COMPLETE)
- Implemented exact two-epoch association/birth-death enumeration with UKF-conditioned states.
- File: `scratch/g4_birth_recovery/p3_block.py`
- Tests pass; partition agreement ≤1.5e-11.

## Stage 2 — Reversible-jump birth/death moves (PROTOTYPE)
- Implemented isolated RJMCMC prototype with birth (C→B) and death (B→C) moves.
- Detailed-balance max error ≈ 0.0039 on 9-state space (200k samples).
- File: `scratch/g4_birth_recovery/rjmcmc_prototype.py`
- Next: integrate birth/death moves into the G4 lag target with UKF state creation/removal and factor terms.

## Stage 3 — Stratified sampling (PROTOTYPE)
- Forced-support floor variant tested on 100 cases: per-det KL median 0.00488 vs 0.00473 (slightly worse), assignment-history coverage 0.268 vs 0.235 (better).
- File: `scratch/g4_birth_recovery/p3_floor.py`
- Verdict: optional variance-reduction layer, not a standalone fix.

## Stage 4 — Evaluation (COMPLETE for P3/P0)
- 1,100 paired cases: P3 per-det KL median 0.0054 vs P0 0.0859; p95 0.0678 vs 0.9422.
- Missing births 442→348.

## Overall assessment
- Literature-backed mechanisms are applicable and partially implemented.
- P3 alone materially improves median and p95 but does not clear the p95 threshold (0.0678 vs 0.05).
- Residual gap likely requires completed RJMCMC birth/death moves plus continuous-state improvements.

## Next actions
1. Integrate RJMCMC birth/death moves into isolated P2 target and test detailed balance on G4-sized small cases.
2. Run paired evaluation of P3 + RJMCMC moves.
3. If p95 still exceeds threshold, investigate UKF approximation and fixed N=512 budget.