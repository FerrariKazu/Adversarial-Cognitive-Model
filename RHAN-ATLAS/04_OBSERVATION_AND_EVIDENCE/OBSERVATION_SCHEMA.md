# Observation Schema

**Status:** NORMATIVE · **Version:** 1.1 · **Schema:** `observation_record.schema.json`

## ObservationRecord (immutable)

| Field | Type | Required | Semantics |
|---|---|---|---|
| `observation_id` | UUID | yes | assigned at commit |
| `schema_version` | string | yes | `1.0` |
| `payload_sha256` | hex64 | yes | SHA-256 of the exact received bytes |
| `content_sha256` | hex64 | yes | SHA-256 of decoded canonical pixels + shape; current scheme is unversioned (ADR-004) |
| `acquisition_id` | UUID | yes | one capture event; retransmissions share it |
| `capture_start_ns` | int64 | yes | UTC ns |
| `capture_end_ns` | int64 | yes | UTC ns; equals start for stills |
| `source` | enum | yes | `camera`, `file`, `sensor`, `user`, `synthetic` |
| `sensor_id` | string | yes | physical/logical sensor |
| `session_id` | string | yes | acquisition session |
| `modality` | enum | yes | `rgb`, `depth`, `audio`, `text`, `metadata` |
| `camera` | object/null | yes | intrinsics/extrinsics or `null` |
| `coordinate_frame` | enum | yes | `image_px`, `camera`, `world`, `unknown` |
| `quality` | object | yes | blur, exposure, resolution, noise; `null` unknown |
| `reliability` | object | yes | estimate + source + calibration version |
| `provenance_confidence` | float [0,1] | yes | confidence in the acquisition metadata |
| `encoder_version` | string/null | yes | null before encoding |
| `relationships` | array | yes | relation ids; may be empty |
| `unknown_fields` | array | yes | names of fields that were unavailable |
| `task_context` | string/null | yes | task/episode id |

## CanonicalObservation

`{canonical_id, observation_id, acquisition_id, content_sha256, canonical_rank,
duplicate_of, exact_retransmission, provenance_group, trusted_provenance}`.

`canonical_rank=0` is the representative; rank>0 are exact copies. An exact copy
never becomes an independent witness.

## Rules

1. `payload_sha256` equality + same `acquisition_id` ⇒ exact retransmission.
2. `content_sha256` equality + different `acquisition_id` ⇒ independent capture
   with identical pixels. It remains a separate acquisition but is **not**
   automatically independent evidence; dependence is `unknown` unless a verified
   relationship exists.
3. Missing fields are `null` and listed in `unknown_fields`; no defaults.
4. Records are append-only; corrections create a new record with a supersedes link.
5. `schema_version` versions this record contract, not the content-hash scheme.
   No hash-scheme identifier is stored in schema `1.0`. Existing hashes are
   unversioned and must not be silently recomputed under a new preimage (ADR-004,
   U-10).
