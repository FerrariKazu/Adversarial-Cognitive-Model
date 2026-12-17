# Architecture Decision Index

**Status:** NORMATIVE INDEX · **Version:** 1.1 · **Date:** 2026-11-26

## Authority classes

- **Architecture** — normative implementation of the accepted architecture.
- **Research design** — planning discipline; not normative architecture.
- **Historical evidence** — research coverage or findings; never promotes itself
  to architecture.

## Decisions

| ADR | Decision | Authority class | Evidence status | Status |
|---|---|---|---|---|
| [ADR-001](ADR_001_FL_RBPF.md) | FL-RBPF as the committed inference core | Architecture | Accepted specification | Accepted |
| [ADR-002](ADR_002_IMAGE_PLANE_STATE.md) | Image-plane 8-D per-entity continuous state | Architecture | Accepted specification | Accepted (initial; UKF details refined by ADR-012) |
| [ADR-003](ADR_003_ASSIGNMENT_PARTITION.md) | Murty + branch-and-bound disjoint assignment partition | Architecture | Implemented + functionally verified (Wave 2) | Accepted |
| [ADR-004](ADR_004_DUPLICATE_HASH.md) | Decoded-RGB content hash for exact duplicates | Architecture | Implemented + functionally verified; versioning **unverified** | Accepted; versioned scheme **UNRESOLVED (U-10)** |
| [ADR-005](ADR_005_STACK.md) | Python 3.10 + NumPy/SciPy core, PyTorch encoders | Architecture | Accepted specification | Accepted |
| [ADR-006](ADR_006_NO_LEARNED_CORE.md) | No learned recurrent evidence core | Architecture | Supported by negative V2/V3 evidence | Accepted |
| [ADR-007](ADR_007_BOUNDARY_CHECKPOINT.md) | Boundary checkpoint is a forward filtering posterior | Architecture | Accepted specification | Accepted |
| [ADR-008](ADR_008_SENSING_COMPUTE.md) | Separate sensing and computation budgets | Architecture | Accepted specification | Accepted |
| [ADR-009](ADR_009_UNKNOWN_DEPENDENCE.md) | Unknown dependence uses sensitivity bands | Architecture | Accepted specification; not validated | Accepted (refined: no authoritative independent posterior) |
| [ADR-010](ADR_010_PROVENANCE_FALLBACK.md) | Missing provenance falls back to frame-mean grouping | Architecture | Superseded | Superseded by ADR-013 |
| [ADR-011](ADR_011_PARTICLE_POPULATION_AND_ASSIGNMENT_BUDGETS.md) | Particle population and assignment budgets | Architecture | Accepted specification | Accepted |
| [ADR-012](ADR_012_UKF_SIGMA_POINTS_AND_DAMPING.md) | UKF sigma points and damping | Architecture | Accepted specification | Accepted |
| [ADR-013](ADR_013_PROVENANCE_UNKNOWNS.md) | Missing provenance is unknown, not frame-mean | Architecture | Accepted specification | Accepted |
| [ADR-014](ADR_014_EXPERIMENTAL_POWER_PLANNING.md) | Statistical power and non-inferiority planning | Research design | **REPORTED / UNVERIFIED**; Forge calculation missing | Accepted as research-design decision |
| [ADR-015](ADR_015_STAGE1C_NEAR_DUPLICATE_COVERAGE.md) | Stage 1C certified near-duplicate coverage boundary | Historical evidence | **HISTORICAL — NEGATIVE COVERAGE FINDING** | Accepted as evidence interpretation |
| [ADR-016](ADR_016_G5_SCOPE_RECONCILIATION.md) | G5-v1 scope reconciliation and normative reallocation | Architecture | Specification-only; no model trained | Proposed — awaiting approval (D-01…D-15); amended by ADR-016-AMD-001 (2026-12-01, Option B co-primary comparators) |
| ADR-016-AMD-001 | Co-primary comparators (Option B): ADR-016 prior-only + DINOv2 prototype flexible; compound acceptance LCB95(Δ₁)>+0.10 AND LCB95(Δ₂)>+0.10 | Architecture | Specification-only; no model trained | Owner-approved amendment (2026-12-01); see `ADR_016_AMENDMENT_001_COMPARATOR_CO_PRIMARY.md` |
| [ADR-021](ADR_021_ASSIGNMENT_CAP_256_AND_P3_SYS_ADOPTION.md) | Assignment cap 256 and P3-SYS production adoption | Architecture | Validated candidate (G4 lock-in) | Accepted |

## Supersession

- ADR-010 is superseded by ADR-013.
- ADR-002 is refined by ADR-012; it is not silently rewritten.
- ADR-004 is not superseded. Its versioned-hash aspect remains unresolved under
  U-10; the current unversioned runtime contract is recorded accurately.
- ADR-014 and ADR-015 supersede no architecture decision. They add planning and
  evidence-boundary records.

## Open issues

- **U-01** — v0.4 and Amendment 1.1 archived byte-for-byte; Amendments 1.2–1.3
  remain absent and the ten-topic clause comparison is incomplete; source
  authority remains open.
- **U-10** — Forge versioned-hash semantics absent; no migration is defined.
- **Stage 1CD source** — original Forge `FINDINGS.md` absent; see
  `17_RESEARCH_TRACEABILITY/LEGACY_STAGE1CD_SOURCE_NOTE.md`.
