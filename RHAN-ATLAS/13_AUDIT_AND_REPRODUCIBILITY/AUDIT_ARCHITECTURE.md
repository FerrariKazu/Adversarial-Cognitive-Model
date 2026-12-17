# Audit Architecture

**Status:** NORMATIVE · **Version:** 1.0

## Append-only log

Every computational step that affects a belief, prediction, or decision appends an
`AuditEntry` with `prev_hash` and `hash` (SHA-256 of canonical JSON). The log is
the authoritative provenance record; belief snapshots are derived.

## Entry types

Observation, canonicalization, duplicate, encoding, measurement, association,
assignment enumeration, weight update, resample, MH move, evidence factor,
dependence, reliability, belief revision, conflict, prediction, acquisition
decision, computation decision, decision, abstention, memory update, failure.

## Required payloads

| Entry | Must contain |
|---|---|
| assignment_enumeration | cap, `N_max`, K, `ε_tail`, algorithm (Murty/B&B), matrix hash |
| weight_update | log Z, ESS, factor ids applied, proposal correction id |
| resample | ESS before/after, systematic draw, ancestry ids |
| mh_move | proposal type, q ratio, target ratio, accept/reject, sweep |
| evidence_factor | factor id, proposition, calibration version, neutral/certificate |
| dependence | relation type, source group, identified flag, sensitivity band |
| decision | belief version, status, conflicts, budget, calibration version, limitations |

## Chain integrity

`hash_i = sha256(prev_hash || canonical_json(entry_without_hash))`. A verifier
recomputes the chain. A broken chain is `INTEGRITY_ERROR`; replay refuses to
silently continue.

## Separation

- **Computational provenance:** recorded ids, values, seeds.
- **Natural-language explanation:** generated from records; must cite ids.
- **Inferred reasoning:** any abductive narrative; labeled `INFERRED`.
- **Historical record:** immutable entries.

An explanation that cannot cite an audit entry is not an audit explanation.

## Retention

Audit is retained longer than snapshots. Retention/deletion is itself audited.
