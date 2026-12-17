# Proposed G4 Row Update for ACCEPTANCE_MATRIX.md (DRAFT — NOT APPLIED)

**Status:** WITHDRAWN pending diagnosis (2026-12-06) — reconstructed seed-777 evidence not reproduced on frozen harness; diagnosis in progress; do not apply.
**Date:** 2026-12-06
**Owner:** Youssef Mekky (signature "Mekky provided")

## Current row (as-is)

`| G4 | Synthetic end-to-end posterior matches oracle | ... | **FAIL against proposed thresholds (measured, not passed)** — post-C1-C T=1 per-detection KL median 0.00856, p95 0.08103, p99 0.14135; T=2 median 0.10893, p95 0.91316, p99 1.36632. ... |`

## Proposed row (for approval)

`| G4 | Synthetic end-to-end posterior matches oracle | (a) Official certification: harness/g4_flrbpf_kl.py cap=256, reference path (use_p3_sys=False), 1000 T=1 + 1000 T=2 complete cases (1078/1000 T=1 attempts). (b) P3-SYS candidate: reconstructed (seed-777) experimental evidence. (c) Shadow validation: reference vs P3-SYS, 52 cases. | **MIXED** — Reference path (current production default, use_p3_sys=False): FAIL. Official run 2026-12-06: T=1 median 0.00906 (pass), p95 0.08518 (FAIL, thr 0.05), p99 0.13743 (FAIL, thr 0.10); T=2 median 0.10068/p95 0.92842/p99 1.26717 (all FAIL). entity_coverage T2 0.86975 (386 missing). P3-SYS candidate (reconstructed, experimental, NOT exact replay): PASS all six — T=1 922 complete median 0.00331/p95 0.03109/p99 0.04432; T=2 300 complete median 0.00072/p95 0.03329/p99 0.05647. Shadow validation: 52/52 status match, 49/52 particle-count match (mismatches only on incomplete cases, by design), 51/51 deterministic replay, UKF alignment OK, entity identity OK. Completeness (cap=256): T=1 1000/1078 (92.8%), 78 incomplete (3-entity/4-detection); T=2 1000/1000. Thresholds unchanged. P3-SYS remains shadow-only pending separate enablement decision. |`

## Notes

- The reconstructed (seed-777) evidence in RHAN-ATLAS-STATUS.md is experimental and is **not** an exact replay of the frozen harness; the official certification run supersedes it for gate purposes.
- Cap=512 (100% completeness) is deferred; not adopted.
- This row is not applied until owner approves.