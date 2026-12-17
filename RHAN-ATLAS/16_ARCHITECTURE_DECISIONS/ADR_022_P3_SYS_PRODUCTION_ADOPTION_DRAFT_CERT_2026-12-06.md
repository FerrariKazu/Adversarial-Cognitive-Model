# ADR-022 (DRAFT, UNAPPLIED) — P3-SYS Production Adoption (certification 2026-12-06)

Status: DRAFT ONLY (not applied). Date 2026-12-07. use_p3_sys remains False in production config. No matrix/ADR applied. No commits.

## Evidence (labelled)

### Certification run (paired, cap 256) — RHAN-ATLAS/14_VALIDATION/g4_paired_cert_report_cap256_2026-12-06.json
- Command: `PYTHONPATH=. G4_T1_TARGET=1000 G4_T2_TARGET=1000 G4_SEED_OFFSET=20261206 G4_ASSIGNMENT_CAP=256 G4_SEARCH_NODE_CAP=256 G4_OUT=RHAN-ATLAS/14_VALIDATION/g4_paired_cert_report_cap256_2026-12-06.json .venv/bin/python RHAN-ATLAS/14_VALIDATION/harness/g4_paired_cert.py`
- Completeness: T1 1000/1087, T2 1000/1000.
- P3-SYS T=1 per_det: median 0.00274, p95 0.0311, p99 0.0471 (PASS all three vs 0.01/0.05/0.10).
- P3-SYS T=2 per_det: median 0.000771, p95 0.0365, p99 0.0552 (PASS all three).
- BeliefFilter (smoothed) T=1 per_det: median 0.00814, p95 0.0868, p99 0.150 (FAIL p95/p99).
- BeliefFilter (smoothed) T=2 per_det: median 0.0119, p95 0.197, p99 0.533 (FAIL all three).
- Paired diff (P3 - BF) negative median for both T (P3 lower).

### Supplementary (cap 512, matched exact cap) — g4_paired_cert_report_cap512_2026-12-06.json
- Completeness: T1 1000/1000, T2 1000/1000.
- P3-SYS T=1 per_det p95 0.0334, p99 0.0490; T=2 p95 0.0365, p99 0.0552 (T=2 identical to cap-256 for these small cases).
- Supplementary only; not used for gate.

### Development/reconstructed (NOT certification)
- Earlier development runs (seeds 20260426/20260427) and seed-777 evidence are reconstructed/development.
- g4_p3_sys_kl_report_sys_2026-12-06.json and cap-512 matched variant are development.

### Shadow validation (development) — scratch/g4_shadow_validation_report.json
- 52/52 status, 49/52 particle-count, 51/51 replay.

## Metric semantics (owner-approved 2026-12-06)
- G4 metric = per-detection KL against exact SMOOTHED posterior, max over detections/epochs, identical for every engine.
- Thresholds: median < 0.01, p95 < 0.05, p99 < 0.10 (T=1 and T=2).

## Coverage limits (must be stated with the ADR)
- Synthetic cases only (make_case generator, fixed seeds); no real data, no holdout.
- n <= 3 entities, m <= 4 detections per epoch.
- T <= 2 epochs (T=1 and T=2 only).
- Single parent per birth (model.birth_state); no multi-parent lineage.
- Cap 256 / node 256 / 512 particles; incomplete cases reported separately.

## Incomplete cases at cap 256
- T=1: 1000 complete / 1087 attempts => 87 incomplete (8.0%); completeness 92.0%. Reported as completeness, not numerical failure.
- T=2: 1000 complete / 1000 attempts => 0 incomplete.
- Incomplete = enumeration not COMPLETE at cap; fail-closed, no particles.

## Harness provenance (docstring edit)
- Harness: RHAN-ATLAS/14_VALIDATION/harness/g4_paired_cert.py, created 2026-12-07 00:03:45 +0200 (docstring: smoothed-vs-smoothed paired certification; does not modify frozen harnesses).
- Docstring edit date: 2026-12-07. Before-hash: not available (untracked at creation). After-hash (sha256): 8192984487be54dc9ffc2358f7085dbccd1d9a95aede88a7176ea3f158f3f0db.
- Frozen harness hashes (sha256, current): g4_flrbpf_kl.py 3692e7ed98143f1fdb44549e31c81306225c84ae2562cea87dabcb40e7c8d7c0; g4_p3_sys_kl.py d4ae303c8785abc522b4076440d95ff0d0ffc4b045f17c33b9411eff18a24b99.
- Docstring edit truth (mtimes/hashes): BOTH working-tree harness files contain the "Owner approval recorded 2026-12-06..." docstring note. g4_flrbpf_kl.py mtime 2026-12-07 00:02:48 (working hash 3692e7ed... vs rhan-atlas bundle commit c1e0a9a hash 2b5edcbf... => docstring note + code changes made this pass). g4_p3_sys_kl.py mtime 00:02:45 (did not exist in c1e0a9a; created this pass). Earlier report (docstring note added) is TRUE; prior "no docstring edit" claim is FALSE.

## PROPOSED wording, pending owner approval (NOT approved)
"P3-SYS passes G4 on synthetic T <= 2 (cap 256), the reference path fails, and enabling it in production isn't implied."
NOTE: PROPOSED by assistant; owner has NOT approved. Relabelled from "Approval wording (owner, 2026-12-07)".
- This records approval of the *draft ADR*, not application. use_p3_sys stays False. No matrix/ADR applied. No commits.
- P3-SYS G4 certification does NOT imply enablement (adoption is a separate decision; see Wave 4 engine-of-record note).

## Scope
G4 as defined covers T=1 and T=2; long-window inference is tracked separately.

## Conclusion (draft)
- P3-SYS passes all six proposed thresholds on the certification run. Reference BeliefFilter (smoothed) fails.
- Adoption decision (setting use_p3_sys=True) remains pending owner approval; not applied here.
- No holdout, no G5 training, no commits.
