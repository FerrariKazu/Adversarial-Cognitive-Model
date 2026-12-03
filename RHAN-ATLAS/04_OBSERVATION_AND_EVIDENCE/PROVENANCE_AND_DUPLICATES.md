# Provenance and Duplicates

**Status:** NORMATIVE · **Version:** 1.1 · **Date:** 2026-11-26

## Identity hierarchy (do not conflate)

| Concept | Test | Consequence |
|---|---|---|
| Payload identity | SHA-256 of received bytes | Detect retransmission |
| Canonical content identity | SHA-256 of decoded RGB pixels + shape | Detect same-pixel copies |
| Acquisition identity | `acquisition_id` | One capture event |
| Exact retransmission | payload + acquisition id match | Collapse to one witness |
| Independent capture | same pixels, different acquisition id | Two records, dependence unknown |
| Near duplicate | perceptual similarity | Probabilistic relation only |

## Deterministic rules

1. Canonical pixels = decoded RGB array, shape `(H,W,3)`, `uint8`, no EXIF
   transpose, no ICC transform, alpha dropped. This matches the encoder's actual
   input; it is **decoded-pixel identity**, not visual identity.
2. Hash input = `f"{H}x{W}x3|" + pixels.tobytes()`.
3. A second observation with the same canonical hash is assigned
   `duplicate_of` the lowest canonical id in its acquisition group; it remains in
   the audit ledger and is excluded from witness counts.
4. Two observations with the same hash but different acquisition ids form a
   `same_content` relation with `dependence=unknown`; they are not merged unless a
   verified shared-acquisition certificate exists.
5. Exact duplicate insertion must leave the set of factors and the posterior
   unchanged bitwise (verified by test).

## Hash-scheme versioning

The current content-hash scheme is **unversioned**. `content_sha256` stores only
an SHA-256 digest of the preimage defined above; no scheme identifier is stored,
and `schema_version=1.0` is not a hash-scheme identifier. Existing hashes remain
valid and must not be recomputed under a new preimage. The Forge versioning source
was not located, so no domain prefix, scheme field, or migration is invented here.
See ADR-004 and U-10.

## Caveats (must be surfaced)

- RGBA alpha and EXIF orientation differences are normalized away because the
  encoder also ignores them.
- Color-profile differences can change decoded pixels; they are hashed as decoded.
- Near duplicates are never canonicalized deterministically.
- Stage 1C tested exact repeats and dataset-level near-duplicate leakage, but not
  certified near-duplicate inference (ADR-015). That coverage gap is not evidence
  for or against near-duplicate handling.

## Validated provenance

Only annotation-derived sequence/frame identifiers are trusted. Filenames are
untrusted (18.4% mismatch on the permitted CO3D split). User uploads receive
`provenance_group=null`, `trusted_provenance=false`, and the safe fallback.
