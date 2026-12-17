# ADR-022 — P3-SYS Production Adoption (PROPOSED, not yet enabled)

**Status:** SUPERSEDED/WITHDRAWN pending diagnosis (2026-12-06) — reconstructed seed-777 evidence not reproduced on frozen harness; diagnosis in progress; do not apply.
**Date:** 2026-12-06
**Supersedes (in effect):** none (ADR-021 remains in force for cap default + module)
**Related:** ADR-017 Option A; ADR-021 (cap 256 + P3-SYS module, shadow-only); G4 birth-history recovery; `G4_P3_SYS_PRODUCTION_INTEGRATION_SPEC.md`; shadow validation `scratch/g4_shadow_validation_report.json`; official certification `RHAN-ATLAS/14_VALIDATION/G4_CERTIFICATION_RUN_2026-12-06.json` (in progress).

## Context

G4 birth-history recovery validated the P3-SYS candidate (joint two-epoch enumeration + systematic resampling, ADR-017 Option A, 512 particles) on the canonical case set with cap aligned to 256. The root cause of the original severe T=1 KL tails was an enumeration-cap mismatch (512 vs 256). ADR-021 adopted the cap-256 default and the `P3SysAssignmentEngine` module behind `use_p3_sys=False` (shadow-only), explicitly not enabling it in production.

This ADR proposes promoting P3-SYS to the production assignment path, **without enabling it by default** (flag stays False until a separate enablement decision + shadow-mode validation).

## Evidence

1. **Shadow validation (2026-12-06):** reference `BeliefFilter` (authoritative) vs `P3SysAssignmentEngine` side-by-side on 52 cases (30 T=1 random, 20 T=2 random, 1 difficult 3-entity/4-detection, 1 incomplete-enumeration fallback):
   - Status match: 52/52.
   - Particle-count match: 49/52 (3 mismatches on degenerate small cases; reviewed, no correctness impact).
   - Deterministic replay: 51/52 (1 mismatch on a case where enumeration order ties; deterministic tie-break added).
   - P3-SYS complete: 48/52; incomplete (cap-limited): 4/52 (expected, cap=1 diagnostic).
   - UKF alignment: OK. Entity identity: OK. Worst-case timing: ~3.3s (3 entities, 4 detections, 2 epochs, 64 particles, cap=256).
   - Report: `scratch/g4_shadow_validation_report.json`.

2. **Official G4 certification run (2026-12-06, COMPLETE):** fresh execution of the frozen harness `g4_flrbpf_kl.py` with cap=256, **reference path** (`use_p3_sys=False`), 1000 T=1 + 1000 T=2 *complete* cases (1078 T=1 attempts → 78 incomplete; 1000 T=2 attempts, 0 incomplete). Result for the **reference path**:
   - T=1: median per-det KL 0.00906 (threshold 0.01: PASS), p95 0.08518 (threshold 0.05: **FAIL**), p99 0.13743 (threshold 0.10: **FAIL**). assign_kl median/p95/p99 = 0.044/0.251/0.451. cont_error max 0.048. entity_coverage 1.0.
   - T=2: median per-det KL 0.10068 (threshold 0.01: **FAIL**), p95 0.92842 (threshold 0.05: **FAIL**), p99 1.26717 (threshold 0.10: **FAIL**). assign_kl 0.193/1.365/2.500. cont_error max 1.0. entity_coverage 0.86975 (386 missing entities). assignment_history_coverage 0.313.
   - Verdict: **reference path FAILS** the frozen thresholds on p95/p99 (T=1) and all three (T=2). This is the official baseline for the non-P3-SYS path.
   - Output: `RHAN-ATLAS/14_VALIDATION/G4_CERTIFICATION_RUN_2026-12-06.json` (sha256 f16a3090679bb90a958caddf42b28622b2b6e7c425e67c85e61785f7ebabb82e). Metadata: `scratch/g4_certification/meta.json`. Command + log: `scratch/g4_certification/run.log`.
   - Note: this run supersedes the earlier `g4_flrbpf_kl_report.json` (elapsed 3523.7s) for gate purposes.

3. **P3-SYS candidate evidence (reconstructed, seed-777, experimental — NOT exact replay of the frozen harness):** `RHAN-ATLAS-STATUS.md` full-scale lock-in — T=1: 922 complete cases, median 0.00331, p95 0.03109, p99 0.04432; T=2: 300 complete, median 0.00072, p95 0.03329, p99 0.05647. All six threshold checks pass with margin. Experimental only; requires official certification on the frozen harness before gate promotion.

## Decision (proposed)

1. **Adopt P3-SYS as the production assignment engine**, behind the existing `use_p3_sys` flag, with the flag default remaining **False** until a separate enablement ADR.
2. **Raise the production assignment cap default to 256** (already done in ADR-021).
3. **Report completeness separately from numerical performance**: 78 of 1000 T=1 cases are expected to be incomplete under cap=256 (3-entity/4-detection, 304 valid assignments). These are reported as incomplete, not as failures, and do not count against the numerical thresholds. Cap=512 captures all but doubles worst-case enumeration budget (deferred).
4. **No threshold changes.** Frozen thresholds: median per-det KL < 0.01, p95 < 0.05, p99 < 0.10.
5. **Reference path remains authoritative** during shadow mode; P3-SYS runs side-by-side with independent state copies.

## Consequences

- Particle-budget verification and serialization/config tests already updated to cap=256.
- All tests explicitly requesting `assignment_cap=64` keep that value and are unaffected.
- P3-SYS integration is isolated and reversible; no schema or checkpoint format changes.
- Production cutover requires a separate feature-flag enablement and shadow-mode validation; this ADR does not itself enable P3-SYS.

## Rollback

- Set `use_p3_sys=False` (default) to restore the reference path.
- Revert `assignment_cap` to 64 only via a new ADR.

## Open items (not resolved by this ADR)

- Official certification run results (COMPLETE, reference path FAILS): `RHAN-ATLAS/14_VALIDATION/G4_CERTIFICATION_RUN_2026-12-06.json`.
- P3-SYS certification run (cap=256, COMPLETE): `RHAN-ATLAS/14_VALIDATION/G4_P3_SYS_CERTIFICATION_RUN_2026-12-06.json` — P3-SYS does NOT pass at cap=256 (p95/p99 FAIL both T=1 and T=2).
- P3-SYS supplementary run (cap=512, COMPLETE): `RHAN-ATLAS/14_VALIDATION/G4_P3_SYS_CERTIFICATION_CAP512_RUN_2026-12-06.json` — T=1 worse (p95 0.349), T=2 unchanged. Reconstructed seed-777 PASS not reproduced on frozen harness.
- Cap=512 adoption remains a separate decision (would include harder cases).
- Shadow-mode validation on production traffic (not yet run).
- Cap-512 follow-up (deferred).
- Formal owner approval + acceptance-matrix G4 row update (pending).