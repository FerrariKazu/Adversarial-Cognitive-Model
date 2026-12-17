# ADR-021 — Assignment Cap 256 and P3-SYS Production Adoption

**Status:** Accepted (owner-approved via G4 production-adoption mission, 2026-12-05)
**Date:** 2026-12-05
**Supersedes (in effect):** ADR-011 assignment-budget default (cap 64) for the
production default; ADR-011 remains the authority for the budget formula.
**Related:** ADR-017 Option A (posterior proposal); G4 production-adoption
recommendation (`G4_PRODUCTION_ADOPTION_RECOMMENDATION.md`); integration spec
(`G4_P3_SYS_PRODUCTION_INTEGRATION_SPEC.md`).

## Context

G4 birth-history recovery validated the P3-SYS candidate (joint two-epoch
enumeration + systematic resampling, ADR-017 Option A, 512 particles,
UKF-conditioned states). The forensic root cause of the severe T=1 KL tails was
an enumeration-cap mismatch: P3 used 512 while the exact reference and official
G4 harness used 256. After aligning P3 to 256, full-scale lock-in passed all
frozen thresholds (T=1: 922 complete cases, median per-det KL 0.00331, p95
0.03109, p99 0.04432; T=2: 300 complete, median 0.00072, p95 0.03329,
p99 0.05647).

A cap comparison experiment showed:
- cap 64: 76.3% complete (237 incomplete)
- cap 256: 92.2% complete (78 incomplete; all n=3,m=4 with 304 valid
  assignments, tail 0.015-0.060)
- cap 512: 100% complete

Accuracy is identical whenever the cap captures the full support.

## Decision

1. **Raise the production assignment cap default from 64 to 256.**
   - `RuntimeConfig.assignment_cap` default becomes 256.
   - `assignment_work_cap = particles_parent * assignment_cap` becomes 131072.
   - `search_node_cap` (4096) and `search_work_cap` (2097152) are unchanged.
   - `verify_particle_budgets.py` is updated to assert the new values.
   - Estimated working memory rises from 144.00 MiB to 192.00 MiB, still
     within the 256 MiB bound.

2. **Adopt P3-SYS behind a reversible feature flag.**
   - New module `rhan_atlas/belief/p3_sys_engine.py` implements
     `P3SysAssignmentEngine`, reusing production enumeration and UKF updates.
   - `RuntimeConfig.use_p3_sys: bool = False` (default False) gates delegation.
   - `BeliefFilter._apply_assignment` remains the reference path and is always
     available for A/B comparison and rollback.
   - When `use_p3_sys` is False, behaviour is byte-for-byte unchanged.

3. **Defer cap 512.** Cap 512 captures all T=1 cases but doubles the
   worst-case enumeration budget; it is tracked as a follow-up ADR if the
   residual 7.8% incomplete (3,4) cases become unacceptable.

## Consequences

- Particle-budget verification and the serialization/config tests are updated to
  the new default.
- All existing tests that explicitly request `assignment_cap=64` keep that value
  and are unaffected.
- P3-SYS integration is isolated and reversible; no schema or checkpoint format
  changes.
- Production cutover requires a separate feature-flag enablement and shadow-mode
  validation; this ADR does not itself enable P3-SYS.

## Rollback

- Set `use_p3_sys=False` (default) to restore the reference path.
- Revert `assignment_cap` to 64 only via a new ADR; the 256 default is the
  validated G4 candidate configuration.