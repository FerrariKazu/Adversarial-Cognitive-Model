# RHAN-ATLAS

**Architecture, Theory, Learning, Audit & Systems.**

This directory is the engineering blueprint for the accepted RHAN v0.4
architecture, with the operative Amendment 1.1 source archived and Amendments
1.2–1.3 still missing. The blueprint now has a Wave 0–3 implementation outside
this directory; the code does not change the normative architecture. No dataset,
research package, or existing application was modified.

## Read in this order

1. `MASTER_SPECIFICATION.md` — consolidated contract and equation index.
2. `00_PROJECT_CHARTER/` — identity, authority, claims, non-goals.
3. `01_REPOSITORY_AUDIT/` — what actually exists and what the research establishes.
4. `02_SYSTEM_ARCHITECTURE/` — subsystems, state ownership, flow, profiles.
5. `03_PERCEPTION/` … `11_SOFTWARE_ENGINEERING/` — implementation-level detail.
6. `12_SCHEMAS/` — machine-readable contracts.
7. `13_AUDIT_AND_REPRODUCIBILITY/` … `14_VALIDATION/` — how correctness is proven.
8. `15_IMPLEMENTATION_ROADMAP/` — dependency-ordered build program.
9. `16_ARCHITECTURE_DECISIONS/` — why each open choice was made.
10. `17_RESEARCH_TRACEABILITY/` — historical findings, preserved.
11. `18_REFERENCE_EXAMPLES/` — worked mathematical cases (not evidence).
12. `19_LIMITATIONS_AND_DEFERRED_CAPABILITIES/` — what is not claimed.

## Status in one line

**Blueprint materialized; Waves 0–3 implemented; G0–G3 `PASS`; G4 `FAIL`; G5–G9 `NOT RUN`.**
Wave 3 is a measurement subsystem with synthetic contract tests, not a held-out
perception result. Historical research results are preserved unchanged; Stage 1C
remains negative, Stage 1D remains conditional. U-01, U-09, and U-10 remain open.

## Important authority note

The v0.4 artifact and Amendment 1.1 are archived byte-for-byte with actual hashes;
Amendments 1.2 and 1.3 remain missing. The ten-topic clause comparison is
incomplete, so no topic is classified as **CONSISTENT**. The master brief remains
the operative authority while U-01 is open; equations not sourced from a repository
artifact are marked **IMPLEMENTATION DETAIL** or **PROVISIONAL**. See
`00_PROJECT_CHARTER/ARCHITECTURAL_AUTHORITY.md` and
`00_PROJECT_CHARTER/SOURCE_AUTHORITY/SPECIFICATION_COMPARISON.md`.

ADR-014 (research design) and ADR-015 (historical evidence) do not change the
normative architecture. ADR-004 records the actual unversioned hash contract and
leaves Forge’s versioning design unresolved.

## Integrity

`MANIFEST.sha256` covers the recorded blueprint files in this directory except
itself. The untracked, unregistered `rhan-system-architecture-specification/`
tree is outside the manifest scope pending a provenance decision. Verify with:

```bash
cd RHAN-ATLAS && sha256sum -c MANIFEST.sha256
```

## Non-modification statement

Wave 3 adds `rhan_atlas/perception/` and its tests outside `RHAN-ATLAS/`; no
V1–V3.1, Stage 1C, Stage 1D, M2, checkpoint, preregistration, dataset, or
`applications/rhan_visual_evidence_workbench_v1/` material was modified.
