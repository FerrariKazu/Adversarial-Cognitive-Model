# Documentation Snapshot — 2026-11-27

**Status:** SNAPSHOT RECORD · **Version:** 1.0 · **Date:** 2026-11-27
**Scope:** verified state of `RHAN-ATLAS/` documentation, manifests, gates, and the
web portal as observed on 2026-11-27. This file is a record, not a gate result.
**Companion:** `ARCHITECTURAL_INCONSISTENCY_REGISTER.md` (AI-001…AI-025).

---

## 1. Repository state

- Working tree: `/home/ferrarikazu/Adversarial Cognitive Model`, git branch
  `rhan-exp`, HEAD `92dc07c` ("Add Stage 0B authorization-gate correction and
  tests").
- `RHAN-ATLAS/` is **untracked** by git (extracted from `RHAN-ATLAS.7z`; not
  under version control). All RHAN-ATLAS state lives on the filesystem only.
- `MANIFEST.sha256` is the single integrity record for RHAN-ATLAS.

## 2. Manifest reconciliation (207 → 241)

The manifest was regenerated several times on 2026-11-27 by parallel
documentation-sync passes. Reconciled counts:

| Count | When / context |
|---|---|
| 207 | Count embedded in the shipped portal bundle (`generated-docs.ts`) at its last build |
| 235–237 | Intermediate counts during the 2026-11-27 morning passes; 235 is consistent with a manifest without the two `__pycache__/*.pyc` entries |
| 237 | Manifest regenerated 04:09, 237/237 OK at verification time; included 2 `__pycache__/*.pyc` entries (hygiene defect, register AI-024, since resolved) |
| 241 | Manifest at snapshot time; adds the inconsistency register plus the new G5-v2 files (`WAVE_03_G5_EXTERNAL_BLOCKERS.md`, `WAVE_03_G5_V2_EVALUATION.md`, `WAVE_03_G5_V2_IMPLEMENTATION_REPORT.md`) |

Verification at snapshot time: 238/241 OK, 3 files transiently FAILED
(`14_VALIDATION/ACCEPTANCE_MATRIX.md`, `CONSISTENCY_REPORT.md`,
`IMPLEMENTATION_STATUS.md`) because they were edited after the 04:09
regeneration by the same documentation-sync pass that produced this snapshot.
The manifest must be regenerated as the final step of the pass; this transient
mismatch is expected churn, not corruption. No historical file was modified.

## 3. Browser-verification discrepancy (874/22) — resolution attempt

An earlier portal browser verification reported "874 OK / 22 FAIL". This was
investigated and **could not be reproduced**:

- The corpus changed at least six times during 2026-11-27 while the portal
  snapshot was frozen, so any single run mixes two different manifest
  generations.
- Reproducing the shipped 207-entry snapshot logic gives **155 OK / 52 FAIL**.
  All 52 failures are non-md manifest entries (JSON reports, fixtures, harness
  scripts, `.pyc`) that legitimately have no doc page; the embedded-manifest
  check self-verifies only embedded content, so these are not integrity
  failures.
- A repo-wide manifest audit (54 manifests): 9,828 OK / 94 FAILED. All 94
  failures are confined to two historical research packages
  (`research/stage1c_pilot_v1`: 37, `research/stage1c_multishard_pilot_v1`: 57)
  and are outside RHAN-ATLAS scope.
- Conclusion: the 874/22 figures are not traceable to any reproducible corpus
  state and are superseded by the counts above. Recorded honestly here rather
  than silently dropped.

## 4. Gate status reconciliation

Authoritative sources: `VERIFICATION_LOG.md` v2.2 and
`14_VALIDATION/ACCEPTANCE_MATRIX.md` v1.5 (2026-11-27).

| Gate | Status | Evidence |
|---|---|---|
| G0–G2 | PASS | Existing Wave 0–2 evidence (VERIFICATION_LOG) |
| G3 | **PASS** | C1 protocol, 2026-11-27; 2000-trial NEES, normalised 0.9833, coverage 0.9475 (`g3_nees_report.json`) |
| G4 | **FAIL (measured)** | Post-C1-C `g4_flrbpf_kl_report_after_c1c.json`: T=1 per-detection KL median 0.008564, p95 0.081028; T=2 median 0.108933, p95 0.913161; support failures T=1 1872 (143 above `1/N`), T=2 396 (80 above `1/N`). Forensic: `WAVE_02_C1_G4_FORENSIC_REPORT.md` |
| G5–G9 | NOT RUN | G5-v2 contract drafted (`WAVE_03_G5_V2_EVALUATION.md`, DRAFT); ADR-016 PROPOSED (partially approved: D-02…D-09, D-12, D-13, D-15 approved; D-01, D-10, D-11, D-14 pending) |

C1 verification breakdown (VERIFICATION_LOG v2.2): C1-A UKF PASS (1e-9);
C1-B PASS; C1-C checkpoint PASS (process-restart); C1-C MH PASS in supported
domain; **C1-C fixed-lag smoothing PARTIAL** (T=2 KL median 0.00625, p95
0.12075; 16 missing exact entities in 80 epoch comparisons).

## 5. Portal staleness

- `rhan-system-architecture-specification/src/lib/generated-docs.ts`: 157 docs
  / 207-entry embedded manifest; 0 mentions of the C1 protocol, G0–G3, or C1–C3.
- Six blueprint md files postdate the portal index build (C1-C implementation
  note, G4 forensic report, three Wave-3 G5 files, ADR-016), plus the
  inconsistency register.
- Remediation is tracked in the documentation-sync plan: wire
  `scripts/build-docs-index.cjs` into `npm run build`, rebuild, and update
  manifest-page verification semantics (md pages vs non-page artifacts).

## 6. Known-missing document

`RUNTIME_LIFECYCLE.md` (referenced by `05_PROBABILISTIC_INFERENCE/
FL_RBPF_SPECIFICATION.md`) was never materialized. It is recorded as missing;
it is not invented here. `WAVE_02_C1_C_CHECKPOINT_MH_SMOOTHER.md` partially
covers its intended role.

## 7. Concurrent-edit record

Corpus mtimes observed during the pass (times +03): ACCEPTANCE_MATRIX 07:29,
IMPLEMENTATION_STATUS 08:01, CONSISTENCY_REPORT 08:27, register 06:21,
G5-v2 files 07:18–07:19, manifest regen 04:09. All statements above are
traceable to the file versions named; a later edit supersedes them.

## 8. Register cross-reference

Inconsistencies driving this pass are catalogued in
`ARCHITECTURAL_INCONSISTENCY_REGISTER.md` v1.0 (AI-001…AI-025, with
derivations D.1–D.3). At snapshot time AI-021/AI-023/AI-024/AI-025 are marked
resolved by this documentation-sync pass; the remainder remain open pending
owner decisions (ADR-016 D-01/D-10/D-11/D-14, G4 contract freeze, G5-v2
execution under B-01…B-10 blockers).
