# Serialization and Storage

**Status:** IMPLEMENTATION DETAIL · **Version:** 1.0

## Formats

| Data | Format | Rationale |
|---|---|---|
| Records/contracts | JSON (UTF-8) | inspectable, schema-validated |
| Particle arrays | `.npz` (float64) | compact, exact |
| Audit log | JSONL + SQLite index | append-only + query |
| Checkpoints | JSON header + npz | atomic, content-addressed |
| Model artifacts | directory + `manifest.json` + SHA-256 | reproducible |

## Determinism

- JSON keys sorted; floats serialized with `repr` (round-trip exact).
- npz arrays little-endian; explicit dtype.
- Hash covers canonical bytes, not the pretty-printed form.
- Timestamps are UTC ns integers.

## Atomicity

Write to `path.tmp`, fsync, rename. A checkpoint is valid only if its header hash
matches the arrays. A partial write is discarded.

## Schema binding

Each record has `schema_version`; loaders validate against
`12_SCHEMAS/*.schema.json` before use. Major mismatch is rejected; minor mismatch
is accepted with unknown fields preserved.

## Retention

Observations and audit entries are retained by policy; belief snapshots may be
compacted but checkpoints required for replay are kept. Deletion is logged and
never resurrects an observation as new evidence.
