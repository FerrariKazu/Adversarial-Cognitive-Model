# Open Decisions (Phases A-G, 2026-12-06)

## D1 — Metric semantics for G4 certification (Phase A)
- **Options:** (a) Certify filtering quantities (compare particles to exact filtering posterior); (b) Certify smoothed quantities (compare to exact smoothed posterior, requiring smoothed particle marginals from the filter).
- **Recommendation:** (a) for the reference path (particles are filtering); document that P3-SYS is smoothed and must be compared to smoothed. Alternatively align both to smoothed by using snapshot.smoothed / resampled smoothed marginals.
- **Consequence:** Determines whether T=2 reference path "fails" (current FAIL under smoothed comparison) or passes (0.0037 median under filtering comparison).

## D2 — Latency budget (Phase D)
- **Observed:** complete worst case (3 entities, 4 detections, 304x304, cap 512) = 35.7 s (enumeration 29.2 s, state construction 5.2 s, UKF 0.8 s). Cap-256 path = ~0.15 s per case; cap-512 node-4096 = ~36 s.
- **Proposed budget:** offline/batch certification only; no real-time requirement. If online use required, cap must stay <=256 or lazy construction needed.
- **Recommendation:** Keep cap 256 for production; defer cap 512 to offline. Do not edit 0.5 s assertion (pre-existing failure).

## D3 — Bias test strength (Phase B)
- **Recommendation:** Adopt per-seed floor/ceil assertion + 2000-seed aggregate tolerance 0.001 (implemented in tests/test_p3_sys_resampling.py).

## D4 — ADR/matrix application (Phase E)
- **Recommendation:** Apply ADR-022 revision + matrix row only after owner reviews Phase A metric decision and cap choice. Drafts provided, unapplied.

## Owner approval recorded 2026-12-06

OWNER APPROVAL (2026-12-06; delete this block if you disagree): G4 metric = per-detection KL against the exact SMOOTHED posterior, maximum over detections and epochs, applied identically to every engine. Thresholds unchanged: median < 0.01, p95 < 0.05, p99 < 0.10 for T=1 and T=2. Gate configuration: assignment cap 256, search node cap 256, 512 particles, incomplete cases reported separately from numerical performance. One certification run on pre-committed fresh seeds (G4_SEED_OFFSET=20261206), no reruns, results recorded as-is whatever they show. Cap-512 with a matched exact_posterior cap is supplementary only. Boundaries: use_p3_sys stays False in normal production config; no matrix or ADR edits (drafts only); no holdout; no G5 training; no commits.

## D5 — Engine of record (2026-12-07; corrected 2026-12-07)
- Decision: Adopt P3-SYS as the engine of record for the synthetic Wave 4 (G6-S) track for T<=2 (G4-certified, cap 256). Long-window (T>=3) inference is a SEPARATE open item, NOT part of G4 and NOT a blocker for Wave 4. The sliding-lookahead prototype is exploratory and did NOT meet any threshold; it is not recorded as a decision and is not promoted.
- Evidence (T<=2): G4 certification cap 256, P3-SYS passes all six thresholds; reference BeliefFilter (smoothed) fails.
- Prototype (exploratory, NOT certified, did not meet thresholds): T=3 (20 cases, n<=2, m<=2, N=64, cap 64): proto per-case max per-det KL MEDIAN 0.289 (p95 1.278) vs BF 0.356 (p95 5.523); threshold median <0.01 -> FAIL. T=4 (15 cases): proto 0.572 (p95 1.746) vs BF 1.260 (p95 10.179); FAIL. Completeness 20/20 and 15/15. cont_error median 1.0 (entity loss) for both engines. Statistic = median over cases of the per-case maximum per-detection KL; N = 20 (T=3), 15 (T=4).
- Boundaries unchanged: use_p3_sys stays False in normal production config; no holdout; no G5 training; no commits; no matrix/ADR applied (drafts only).

## D6 — Bootstrap CIs (2026-12-07)
- 95% bootstrap CIs (10,000 resamples over cases) added for the six per-detection thresholds, both engines, cap 256 and cap 512. See scratch/task1_bootstrap_ci.json.
- Paired per-case KL difference (P3-BF) median: T1 -0.00256 (CI -0.00289,-0.00204); T2 -0.00603 (CI -0.00727,-0.00546). Both CIs exclude zero (P3 lower).

## D7 — Sliding-lookahead study (2026-12-07; corrected 2026-12-07)
- Status: exploratory, NOT certified, did NOT meet any threshold. Not recorded as a decision. Long-window tracked separately.
- T=3: 20 cases, n<=2, m<=2, N=64, cap 64. Proto per-case max per-det KL MEDIAN 0.289 (p95 1.278), BF 0.356 (p95 5.523). Threshold median <0.01 -> FAIL for both. Proto complete 20/20.
- T=4: 15 cases, n<=2, m<=2, N=64, cap 64. Proto 0.572 (p95 1.746), BF 1.260 (p95 10.179). FAIL for both. Proto complete 15/15.
- P3-SYS applied once to full window: N/A for T>=3 (engine supports max 2 observations).
- Limitation: cont_error median 1.0 (entity loss) for both engines on T=3/T=4 (missing birth entities due to finite sampling); reported, not hidden. No claims beyond n<=2, m<=2.
- Debug (Task 1): checked whether cont_error 1.0 is an entity ID-mapping artifact. Birth IDs match format b{epoch}_{det} on both sides; missing births are due to finite sampling/resampling, not ID naming. Block-boundary prediction bug (states not predicted between blocks) also fixed. Canonicalization added to scorer; matched-only continuous error is much lower (e.g. 0.095 median for proto T=3, N=16), but strict (with 1.0 for missing) remains 1.0.
