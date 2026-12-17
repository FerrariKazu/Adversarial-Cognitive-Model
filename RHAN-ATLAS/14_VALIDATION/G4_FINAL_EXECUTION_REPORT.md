# G4 — Final Execution Report (Correctness Closure)

**Date:** 2026-12-04
**Status:** G4 remains **FAIL** (no threshold satisfied for T=2; T=1 per-detection median
is within threshold but p95/p99 and support criteria are not evaluated as pass).
**Proposal contract:** ADR-017 Option A (posterior) — frozen.
**Particle budget:** 512 (unchanged).

## 1. Contract verification

- ADR-017 status: **APPROVED** (Option A, posterior proposal), recorded in
  `16_ARCHITECTURE_DECISIONS/ADR_017_ASSIGNMENT_PROPOSAL_CONTRACT.md`.
- `IMPORTANCE_WEIGHTING.md` v1.2: posterior contract; `log w = log Z`; Γ term
  dropped; no `+log K_actual`; `k_actual = 1`.
- `rhan_atlas/inference/weights.py` docstring corrected.
- `rhan_atlas/belief/filter.py`: unchanged (already implements frozen contract).
- AI-007 register entry: **CLOSED** (2026-12-04); recorded in
  `VERIFICATION_LOG.md` (G4 final execution preparation pass).
- Weight accounting verified to 2.84e-14 (unchanged from forensic audit).

## 2. Preregistration verification

- V-01 (`PROBABILISTIC_VALIDATION.md`): "1000 synthetic small problems | median KL < 0.01".
  Does not state a horizon; G6-S §4 (G4 KL protocol) explicitly includes T=2
  (N≤2, M≤2) with the same proposed thresholds (median < 0.01, p95 < 0.05,
  p99 < 0.10). Owner decision: same threshold applies to T=2; reported
  separately (not advisory).
- G6-S synthetic track: no conflict with the interim checkpoint semantics.
- Thresholds preserved (no change): median per-detection KL < 0.01; p95 < 0.05;
  p99 < 0.10; support criterion interpreted per the three-way restatement (§4).

## 3. Regression results

New test module `tests/test_rhan_atlas_g4_regression.py` (4 tests, all pass):

- `_current_epoch_target` is **not constant** across distinct assignments
  (verified on a 2-entity/2-detection case).
- `_current_epoch_target` evaluated value matches `_evaluate_one_assignment`'s
  log-joint in the supported domain (exact to 1e-9).
- Forced resampling runs and produces uniform weights (diagnostic path).
- MH detailed-balance reference (reuses existing test).

Existing C1 probabilistic tests: 11/11 pass.

## 4. Harness changes

`RHAN-ATLAS/14_VALIDATION/harness/g4_flrbpf_kl.py` now records, per case and in
aggregate:

- Raw support failures (`support_failures`).
- Above-1/N support failures (`support_failures_above_floor`).
- Structural proposal-support violations (absence statistically implausible
  under a supporting proposal; `(1-p)^N < 0.01`).
- Missing-entity counts and list (`missing_entities`, `missing_entity_count`).
- Entity coverage (`entity_coverage`).
- Assignment-history coverage (`assignment_history_coverage`).
- Expected finite-sample coverage (`expected_finite_sample_coverage`).
- Existing KL and continuous-error metrics (unchanged).
- Deterministic `case_id` (T1-000000 …, T2-000000 …).
- Independent T=1 and T=2 batches with separate seeded RNGs.
- `G4_ESS_FRACTION` and `G4_FORCE_RESAMPLE` env overrides (diagnostic).

No inference algorithm changed (default `force_resample=False`).

## 5. Frozen manifests and hashes

`RHAN-ATLAS/14_VALIDATION/G4_EXECUTION_FREEZE_MANIFEST.json` records:

- Freeze date 2026-12-04; proposal contract ADR-017 Option A; 512 particles.
- T=1 target 1000, T=2 target 1000 (minimum 500).
- Seed bases: T1 `20260426`, T2 `20260427` (offset 0).
- Thresholds: per-detection KL median 0.01, p95 0.05, p99 0.10.
- SHA-256 of 10 artifacts (filter.py, weights.py, runtime.py, resample.py,
  flrbpf_reference.py, harness, IMPORTANCE_WEIGHTING.md, ADR-017,
  C1 tests, regression tests).

## 6. Per-case and aggregate results (ordinary run)

Report file: `RHAN-ATLAS/14_VALIDATION/g4_flrbpf_kl_report.json`
(1000 T=1 + 1000 T=2, 512 particles, elapsed 3523.7 s).

### T=1 (n=1000)

| Metric | median | p95 | p99 | max |
|---|---|---|---|---|
| per-detection KL | 0.00906 | 0.08518 | 0.13743 | 0.26394 |
| full-assignment KL | 0.04416 | 0.25139 | 0.45087 | 0.86175 |
| continuous error | 0.00795 | 0.02554 | 0.03564 | 0.04802 |

- Support failures (raw): 1883 total.
- Support failures (above 1/N): 159 total.
- Structural proposal-support violations: 3.
- Missing entities: 0 total; entity coverage mean 1.0.
- Assignment-history coverage mean: 0.4595.
- Expected finite-sample coverage mean: 0.9696.

### T=2 (n=1000)

| Metric | median | p95 | p99 | max |
|---|---|---|---|---|
| per-detection KL | 0.10068 | 0.92842 | 1.26717 | 2.05754 |
| full-assignment KL | 0.19300 | 1.36542 | 2.49972 | 4.96161 |
| continuous error | 0.08432 | 1.00000 | 1.00000 | 1.00000 |

- Support failures (raw): 2002 total.
- Support failures (above 1/N): 381 total.
- Structural proposal-support violations: 63.
- Missing entities: 386 total; entity coverage mean 0.8698.
- Assignment-history coverage mean: 0.3132.
- Expected finite-sample coverage mean: 0.9658.

## 7. T=1 and T=2 distributions

T=1 per-detection KL median 0.00906 is just under the 0.01 threshold; p95 0.085
and p99 0.137 exceed the proposed 0.05/0.10 tails. T=2 per-detection KL median
0.10068 is ~10× the threshold, with heavy tail (p95 0.928, p99 1.267). The
two horizons are reported separately; T=2 is not advisory.

## 8. Support and coverage results

- Entity coverage is complete at T=1 (1.0) but degraded at T=2 (0.8698 mean),
  with 386 missing-entity cases — consistent with the forensic finding that T=2
  errors are dominated by histories that exist exactly but receive no particle.
- Assignment-history coverage is low (T=1 0.4595, T=2 0.3132), reflecting the
  combinatorial growth of assignment histories at T=2.
- Expected finite-sample coverage under the exact reference is ~0.97 for both
  horizons, indicating most above-floor omissions are consistent with Monte
  Carlo finite-sample effects rather than structural proposal exclusion; only 3
  (T=1) / 63 (T=2) labels are statistically implausible under a supporting
  proposal (structural violations).

## 9. Forced-resampling diagnostics

Report file: `RHAN-ATLAS/14_VALIDATION/g4_flrbpf_forced_resample_report.json`
(100 T=1 + 50 T=2, `force_resample=True`, diagnostic only — not mixed into
gate metrics).

| Horizon | per-det KL median | full-assign KL median |
|---|---|---|
| T=1 (forced) | 0.00641 | (see report) |
| T=2 (forced) | 0.07047 | (see report) |

Forced resampling does not degrade T=1 marginals (consistent with the posterior
proposal: equal weights make resampling a no-op distributionally) and slightly
improves T=2 median, consistent with reducing weight degeneracy. This is a
diagnostic only; the ordinary G4 result stands.

## 10. Threshold evaluation

- V-01 per-detection KL median < 0.01:
  - T=1: 0.00906 < 0.01 → **median passes**, but p95 0.085 > 0.05 and
    p99 0.137 > 0.10 fail the proposed tail thresholds.
  - T=2: 0.10068 > 0.01 → **fails**.
- Support criterion (three-way): raw omissions (1883/2002) are largely
  finite-sample; above-floor omissions (159/381) and structural violations (3/63)
  remain. The "zero support failures" acceptance condition cannot be met at
  finite N for below-floor labels; the three-way restatement is recorded as the
  explicit interpretation.
- G4 remains **FAIL**.

## 11. Final G4 decision

**G4 = FAIL.** The ordinary execution under the frozen Option A contract does
not satisfy the original acceptance criteria: T=2 per-detection KL median
(0.10068) is an order of magnitude above the 0.01 threshold; T=1 passes the
median but not the proposed tail thresholds; support/coverage criteria are not
met. No threshold, particle budget, or gate verdict was changed. No protected
data was accessed. No Git commit was made.

## 12. Remaining limitations

- T=2 failure is dominated by history support and MH non-activation; the
  current-epoch MH target is exact but full-lag rejuvenation remains disabled
  (death transitions, proposition factors).
- AI-018 documentation correction (a: restrict MH target to forward posterior
  at τ, or b: restrict MH reassignment to epochs > τ) is pending owner choice;
  interim position recorded; does not block G4 execution but constrains
  full-lag MH work.
- Continuous finite-horizon FL-RBPF exact reference is not built; continuous
  quantities remain partially validated.
- 12/16 ambitions remain documentation-only (pre-existing).
- Forced-resampling diagnostic is a small subset (100/50); not mixed into gate
  metrics.
