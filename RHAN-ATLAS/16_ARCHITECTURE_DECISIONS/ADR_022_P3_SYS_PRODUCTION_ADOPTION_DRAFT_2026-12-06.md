# ADR-022 (DRAFT, UNAPPLIED) — P3-SYS Production Adoption

Status: DRAFT ONLY (not applied). Date 2026-12-06.

## Evidence
(a) Frozen harness (cap 256): RHAN-ATLAS/14_VALIDATION/g4_p3_sys_kl_report_sys_2026-12-06.json. T1 median per_det 0.00238/p95 0.0334/p99 0.0415; assign 0.0235/0.1267/0.2011; cont 0.00199. T2 median per_det 0.000837/p95 0.0328/p99 0.0516; assign 0.0369/0.3287/0.5742; cont 0.0254. Structural 0 both. Missing entities T2 270. Completeness T1 1000/1078, T2 1000/1000.
(b) Matched-cap supplementary (cap 512): g4_p3_sys_kl_report_sys_cap512_matched_2026-12-06.json. Structural 0. T1 per_det 0.00405/0.03570/0.05347.
(c) Reconstructed (seed-777): experimental, NOT exact replay; superseded for gate purposes.
(d) Shadow validation: scratch/g4_shadow_validation_report.json — 52/52 status, 49/52 particle-count (3 incomplete by design), 51/51 replay, UKF OK, entity identity OK.

## Metric semantics (Phase A)
Reference path T=2 particles are filtering; harness compares to smoothed exact => metric mismatch. Filtering-vs-filtering median 0.0037. P3-SYS is smoothed. Owner decision D1 required before applying.

## Superseded statements (append, not delete)
- "cap 512 fails worse" -> superseded: failure was cap/truncation mismatch (engine 304 options vs exact 256), not sampling. Matched cap gives TV ~1e-16.
- "P3-SYS does not pass at either cap" -> superseded pending metric decision.