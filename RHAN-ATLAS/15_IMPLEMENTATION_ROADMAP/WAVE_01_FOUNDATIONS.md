# Wave 1 — Deterministic Foundations

**Status:** PLANNING TARGET · **Version:** 1.0

## Deliverables

- `contracts`: dataclasses + JSON Schema binding for all records.
- `observation`: validation, payload/content hashes, canonicalisation, store.
- `evidence`: factor/group/dependence records (data only).
- `audit`: append-only JSONL + hash chain + SQLite index.
- `serialization`: atomic JSON/npz, canonical hashing.
- `config`: typed runtime config and limits.

## Interfaces

`commit`, `canonicalize`, `append`, `write_checkpoint`, `load`, `validate`.

## Mathematical requirements

- SHA-256 over canonical decoded pixels + shape.
- Duplicate collapse is deterministic and idempotent.
- Neutral certificate check is exact.

## Tests

P-01, P-02, P-03, P-05, P-06, P-13; schema round-trip; audit chain verify.

## Acceptance

G1: duplicate invariance bitwise; neutral factor zero; serialization byte-stable.

## Resources

CPU only; < 1 GB; no model.

## Rollback

Revert to the previous schema minor version; keep records readable.
