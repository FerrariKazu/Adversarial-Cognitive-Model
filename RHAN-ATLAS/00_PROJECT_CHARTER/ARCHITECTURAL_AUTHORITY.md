# Architectural Authority and Source Hierarchy

**Status:** NORMATIVE · **Version:** 1.2 · **Date:** 2026-11-26

## Authority order

1. **Accepted target architecture.** The RHAN Full Vision Architecture v0.4 with
   Amendments 1.1, 1.2 and 1.3; later amendments supersede earlier clauses where
   explicitly stated. This blueprint consolidates that contract.
2. **This blueprint.** Where the target architecture leaves an implementation
   mechanism open, this blueprint selects one and records it as an Architecture
   Decision Record (ADR). A selection here may not contradict (1).
3. **Historical research record.** Research packages under `research/` establish
   what was measured and what it means. They constrain claims; they do not define
   the target architecture.
4. **Existing code.** Code is evidence of what is implemented. It does not
   authorize changing the target contract.

## Source-authority finding (must be read)

The supplied v0.4 dossier and Amendment 1.1 are now archived byte-for-byte:

- v0.4: 70,078 bytes, SHA-256
  `d11c4869449618f414bfcd985717df7c1c1ac0c7e503c005dd0b404903ab54b9`;
- Amendment 1.1: 42,274 bytes, SHA-256
  `9057061642eb2a040a566122d55637f8db91035c083aa1dc5f3618f1b1276b05`.

Amendments 1.2 and 1.3 remain absent. U-01 remains **OPEN** because the full
authority set is incomplete and the clause-level comparison has not been
completed.

Consequences:

- The available source text is preserved and may be compared; no missing text was
  reconstructed.
- No priority-topic class is assigned yet. `SOURCE_AUTHORITY/SPECIFICATION_COMPARISON.md`
  records the comparison as partial, not as agreement.
- The document-level supersession statement in Amendment 1.1 is preserved; an
  exact clause-level map is not yet established. Missing-amendment supersession is
  not claimed.
- If Amendments 1.2 and 1.3 are later supplied, archive them byte-for-byte, verify
  their hashes, complete the comparison, and update this file.
- No historical result was inferred from a filename, summary, or the source gap.

## Separate Forge research line

The Forge research line is not a source of normative architecture. ADR-014 is a
**research-design** record whose power result is **REPORTED / UNVERIFIED**;
ADR-015 is a **historical evidence boundary**. Neither supersedes v0.4, an
amendment, or an ATLAS architecture decision.

## Status vocabulary

NORMATIVE, IMPLEMENTATION DETAIL, PLANNING TARGET, VALIDATION TARGET, PROVISIONAL,
DEFERRED, UNSUPPORTED, HISTORICAL. A capability also carries an evidence level:
specified, designed, implemented, functionally verified, experimentally
demonstrated, generalized, operationally validated. Documentation completeness
never advances the evidence level.

## Non-modification rule

This blueprint is additive. It does not modify V1–V3.1, Stage 1C, Stage 1D, M2,
checkpoints, preregistrations, datasets, or the existing workbench application.
