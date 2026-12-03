# Source Supersession Map

**Status:** PARTIAL — v0.4 + 1.1 archived; 1.2/1.3 missing · **Version:** 1.2 · **Date:** 2026-11-26

This map records the authority roles and only the supersession structure that is
explicit in the available source text. It contains no reconstruction of missing
source language.

## Authority sequence

| Order | Source | Recorded role | Supersedes | Verification |
|---:|---|---|---|---|
| 1 | RHAN Full Vision Architecture v0.4 | Original base architecture | Earlier RHAN architecture versions | **ARCHIVED / BYTE-IDENTICAL** |
| 2 | Amendment 1.1 | Solver and related architectural refinement | The corresponding inference, model, training, visual-perception, runtime, milestone, and validation sections of the prior dossier | **ARCHIVED / BYTE-IDENTICAL; document-level scope explicit; exact clause list not yet mapped** |
| 3 | Amendment 1.2 | Subsequent refinement of relevant mathematical clauses | Only the earlier clauses it explicitly names, including any Amendment 1.1 clause | **MISSING** |
| 4 | Amendment 1.3 | Subsequent refinement of relevant runtime clauses | Only the earlier clauses it explicitly names, including any Amendment 1.1 or 1.2 clause | **MISSING** |

Amendment 1.1's own opening states that it supersedes the corresponding
inference, model, training, visual-perception, runtime, milestone, and validation
sections of the previous dossier. That document-level statement is now preserved
in the archived bytes. It is not a substitute for a clause-by-clause map.

## Rules

1. v0.4 is the base architecture. Later amendments are not back-ported into v0.4
   and do not retroactively appear in its original wording.
2. An amendment supersedes only the clauses it explicitly names. For Amendment
   1.1, the named section classes are recorded; the exact clause list remains
   **not mapped**.
3. A later amendment is read after the earlier source it refines. It does not erase
   the earlier text from the historical record.
4. No clause is marked superseded from an implementation document, summary, ADR, or
   the current ATLAS specification alone.
5. Amendments 1.2 and 1.3 cannot be mapped until their originals are supplied and
   archived byte-for-byte.

## Current clause-level map

**Incomplete.** The available v0.4 and Amendment 1.1 are preserved, but:

- the exact v0.4 sections superseded by Amendment 1.1 have not been enumerated;
- no section of v0.4 or Amendment 1.1 is marked superseded by Amendment 1.2;
- no section of v0.4, Amendment 1.1, or Amendment 1.2 is marked superseded by
  Amendment 1.3;
- the current ATLAS specifications are not treated as a substitute source.

U-01 remains **OPEN**. See `ARCHIVE_INDEX.json` and
`SPECIFICATION_COMPARISON.md`.
