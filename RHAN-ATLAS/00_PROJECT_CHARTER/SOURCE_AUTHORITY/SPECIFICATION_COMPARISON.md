# Source-to-ATLAS Specification Comparison

**Status:** PARTIAL — v0.4/1.1 archived; 1.2/1.3 missing; **no clause class assigned** ·
**Version:** 1.2 · **Date:** 2026-11-26

## Scope

This document is the required comparison between the RHAN Full Vision Architecture
v0.4 plus Amendments 1.1–1.3 and the current ATLAS specifications, with priority on
`04_OBSERVATION_AND_EVIDENCE/` and `05_PROBABILISTIC_INFERENCE/`.

## Available and missing source text

- v0.4 is archived byte-for-byte at
  `verbatim/RHAN_FULL_VISION_ARCHITECTURE_v0.4_source.txt` (70,078 bytes,
  SHA-256 `d11c4869…ab54b9`).
- Amendment 1.1 is archived byte-for-byte at
  `verbatim/AMENDMENT_1_1_SOLVER_REFINEMENT.md` (42,274 bytes,
  SHA-256 `905706…6b05`).
- Amendments 1.2 and 1.3 are missing.

The available sources permit a future clause-level comparison. This version does
not yet assign the six classification labels because the comparison matrix has not
been completed, and the full authority set is incomplete. That is an explicit
absence of completed evidence, not a finding of agreement.

## Classification policy

The requested classes remain:

- **CONSISTENT** — same material content, allowing editorial expression differences.
- **EXPLICITLY SUPERSEDED** — an amendment names and replaces the earlier clause.
- **IMPLEMENTATION DETAIL** — ATLAS selects a mechanism where the source leaves it open.
- **PROVISIONAL** — ATLAS states an assumption or target not established by the source.
- **CONFLICT** — the clauses cannot both be true.
- **NOT REPRESENTED** — the source clause has no corresponding ATLAS clause.

No class is assigned without an explicit clause comparison. “Comparison not
executed” is not one of these classes and is not used as a disguised
**CONSISTENT** finding.

## Priority-topic matrix

Each row records the current ATLAS location and the comparison status. The phrase
**NOT ASSIGNED — clause comparison incomplete** means exactly that; it is not a
classification.

| Topic | Current ATLAS clause(s) | Source text available | Status |
|---|---|---|---|
| Evidence ledger and factor representation | `04_OBSERVATION_AND_EVIDENCE/EVIDENCE_FACTOR_MODEL.md`; `OBSERVATION_SCHEMA.md`; `12_SCHEMAS/evidence_factor.schema.json` | v0.4 + 1.1; 1.2/1.3 missing | **NOT ASSIGNED — clause comparison incomplete** |
| Relationship and dependence semantics | `04_OBSERVATION_AND_EVIDENCE/DEPENDENCE_MODEL.md`; ADR-009; ADR-013 | v0.4 + 1.1; 1.2/1.3 missing | **NOT ASSIGNED — clause comparison incomplete** |
| Joint probability model | `05_PROBABILISTIC_INFERENCE/JOINT_PROBABILITY_MODEL.md` | v0.4 + 1.1; 1.2/1.3 missing | **NOT ASSIGNED — clause comparison incomplete** |
| Factor graph versus runtime inference algorithm | `JOINT_PROBABILITY_MODEL.md`; `FL_RBPF_SPECIFICATION.md` | v0.4 + 1.1; 1.2/1.3 missing | **NOT ASSIGNED — clause comparison incomplete** |
| FL-RBPF selection | `FL_RBPF_SPECIFICATION.md`; ADR-001 | v0.4 + 1.1; 1.2/1.3 missing | **NOT ASSIGNED — clause comparison incomplete** |
| Association and existence semantics | `05_PROBABILISTIC_INFERENCE/ASSOCIATION_ENUMERATION.md`; `MURTY_ASSIGNMENT.md`; `BRANCH_AND_BOUND.md`; ADR-003 | v0.4 + 1.1; 1.2/1.3 missing | **NOT ASSIGNED — clause comparison incomplete** |
| Particle proposal and importance weighting | `05_PROBABILISTIC_INFERENCE/IMPORTANCE_WEIGHTING.md`; `PARTICLE_MODEL.md` | v0.4 + 1.1; 1.2/1.3 missing | **NOT ASSIGNED — clause comparison incomplete** |
| Fixed-lag filtering and smoothing | `05_PROBABILISTIC_INFERENCE/FIXED_LAG_SMOOTHING.md`; `BOUNDARY_CHECKPOINT.md`; ADR-007 | v0.4 + 1.1; 1.2/1.3 missing | **NOT ASSIGNED — clause comparison incomplete** |
| Observation provenance and duplicate handling | `04_OBSERVATION_AND_EVIDENCE/PROVENANCE_AND_DUPLICATES.md`; ADR-004; ADR-013 | v0.4 + 1.1; 1.2/1.3 missing | **NOT ASSIGNED — clause comparison incomplete** |
| Dependence uncertainty and shared causes | `04_OBSERVATION_AND_EVIDENCE/DEPENDENCE_MODEL.md` §4; ADR-009 | v0.4 + 1.1; 1.2/1.3 missing | **NOT ASSIGNED — clause comparison incomplete** |

## Architectural-layer clarification preserved

The current ATLAS deliberately distinguishes:

- the **joint probability model** and its factor graph; and
- the **FL-RBPF** operational inference algorithm selected by ADR-001.

This ADR does not infer a conflict from that layering. The factor graph describes
the probability model; FL-RBPF describes how the model is approximated and
executed. Whether this distinction matches v0.4 and Amendment 1.1 requires the
clause comparison that has not yet been completed.

## Wave 3 note

The Wave 3 implementation was checked against the available v0.4 visual-perception
section and Amendment 1.1 §2, and its traceability is recorded in
`14_VALIDATION/WAVE_03_TRACEABILITY.md`. That is implementation traceability, not a
formal `CONSISTENT` classification of the broader specification set.

## Required next action

1. Supply the original Amendments 1.2 and 1.3.
2. Archive each byte-for-byte in `verbatim/` and update `ARCHIVE_INDEX.json`.
3. Execute the clause-level comparison for all ten priority topics.
4. Record each class and citation explicitly.
5. Leave U-01 open until steps 1–4 are complete.

No specification was rewritten to remove a difference that could not be observed.
