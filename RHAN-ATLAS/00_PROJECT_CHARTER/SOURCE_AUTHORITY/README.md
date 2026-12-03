# Source Authority Archive

**Status:** PARTIAL ARCHIVE · **U-01 remains OPEN** · **Version:** 1.2 · **Date:** 2026-11-26

This directory is the permanent source-authority archive for the accepted target
architecture. It exists so that every later edit can be checked against the
original accepted source language rather than against a reconstruction.

## Current contents

- `ARCHIVE_INDEX.json` — source artifacts, actual archive hashes, and missing-source status.
- `SUPERSESSION_MAP.md` — authority sequence and the explicitly unestablished
  clause-level supersession map.
- `SPECIFICATION_COMPARISON.md` — required source-to-ATLAS comparison, still
  incomplete because Amendments 1.2 and 1.3 are absent and the available sources
  have not been clause-mapped.
- `MISSING_SOURCE_NOTICE.md` — notice for the two still-missing amendments.
- `verbatim/` — byte-exact archived originals.

## Current archive state

| Artifact | Expected / actual | State |
|---|---|---|
| v0.4 dossier | 70,078 bytes; SHA-256 `d11c4869449618f414bfcd985717df7c1c1ac0c7e503c005dd0b404903ab54b9` | **ARCHIVED / BYTE-IDENTICAL** |
| Amendment 1.1 | 42,274 bytes; SHA-256 `9057061642eb2a040a566122d55637f8db91035c083aa1dc5f3618f1b1276b05` | **ARCHIVED / BYTE-IDENTICAL** |
| Amendment 1.2 | original absent | **MISSING** |
| Amendment 1.3 | original absent | **MISSING** |

The v0.4 archive digest matches the supplied reference digest exactly. No prior
expected digest was recorded for Amendment 1.1; its archive digest is computed
from the archived bytes. CRLF line endings were preserved by both copies.

U-01 remains **OPEN** because Amendments 1.2 and 1.3 are still missing and a
clause-level comparison of the available v0.4/1.1 sources is not complete.

## Verbatim rule

No file in this archive may paraphrase, reconstruct, summarize, or approximate
missing source language. Supplied originals are copied byte-for-byte into
`verbatim/`, checked with `cmp`, and recorded in `ARCHIVE_INDEX.json` with actual
size and SHA-256.

## Verification rule

For every archived artifact:

1. compare byte count with the supplied or recorded original;
2. compute SHA-256 from the archived bytes;
3. record the result in `ARCHIVE_INDEX.json`;
4. reject a normalized, reformatted, line-ending-converted, or reconstructed
   substitute.
