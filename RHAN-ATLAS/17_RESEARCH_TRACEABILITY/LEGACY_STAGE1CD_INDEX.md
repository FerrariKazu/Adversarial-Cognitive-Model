# Legacy Stage 1CD Research Traceability

**Status:** HISTORICAL · **Source status:** **MISSING — NOT ARCHIVED**
**Version:** 1.0 · **Date:** 2026-11-26

## Origin

The intended source is the separate Forge research line:

```
legacy/stage1cd/FINDINGS.md
```

That worktree and file were not located in this repository or the available
worktree registry. No copy, summary, or reconstruction is stored here. The exact
original path, size, digest, and provenance remain unknown.

The missing-source record is
[`LEGACY_STAGE1CD_SOURCE_NOTE.md`](LEGACY_STAGE1CD_SOURCE_NOTE.md).

## Historical scope

The missing document belongs to the Forge Stage 1C/1D research line. Its detailed
contents cannot be stated without the original. It is retained as a traceability
slot, not as evidence that any particular experiment occurred.

## Relationship to Stage 1C and Stage 1D

- **Stage 1C:** The local ATLAS trace remains
  [`STAGE_1C.md`](STAGE_1C.md). Stage 1C's primary result was negative and remains
  unchanged. Its exact-duplicate invariance tests and dataset-level near-duplicate
  leakage adjudication are distinct from certified near-duplicate handling.
- **Stage 1D:** The local trace remains [`STAGE_1D.md`](STAGE_1D.md). Stage 1D is
  conditional and was not run. No Stage 1D condition, pilot, or result is
  transferred into Stage 1C.
- **Forge line:** The missing `FINDINGS.md` is separate research-line material. It
  does not automatically supersede or extend the ATLAS specifications.

## Referring ADRs

| ADR | Relationship |
|---|---|
| [ADR-014](../16_ARCHITECTURE_DECISIONS/ADR_014_EXPERIMENTAL_POWER_PLANNING.md) | Records a Forge power result as **REPORTED / UNVERIFIED** because the calculation source is missing. It does not claim the missing `FINDINGS.md` contained that calculation. |
| [ADR-015](../16_ARCHITECTURE_DECISIONS/ADR_015_STAGE1C_NEAR_DUPLICATE_COVERAGE.md) | Records the certified near-duplicate coverage boundary. Its local corroboration is the Stage 1C closeout and claims register, not the missing Forge file. |

## Relevant to ATLAS

- The **evidence boundary**: Stage 1C did not test certified near-duplicate
  handling.
- The **planning lesson**: sequence is the independent unit; approximately 1,300 is
  a conditional reported value, not a universal requirement.

These are captured in ADR-015 and ADR-014 respectively.

## Remains separate research-line material

- Any Forge architectural choices not explicitly requested for ATLAS.
- Any Forge Stage 1C/1D condition construction, observations, or results not
  corroborated by the local Stage 1C record.
- Any contents of the missing `FINDINGS.md` that are not quoted from the original.

## Non-promotion rule

This index is historical evidence. It does not promote a reported result to a
verified result, does not make a historical finding normative architecture, and
does not change G0–G2 or any Stage 1C/1D status.
