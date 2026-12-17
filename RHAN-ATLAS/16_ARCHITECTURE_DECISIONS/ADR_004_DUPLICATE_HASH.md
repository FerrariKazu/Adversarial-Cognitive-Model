# ADR-004 — Decoded-RGB Content Hash for Exact Duplicates

**Status:** Accepted · **Versioning status:** **UNRESOLVED**
**Authority class:** Normative architecture / implementation contract
**Evidence status:** Implemented and functionally verified for the current
unversioned scheme; Forge version-tagging provenance **UNVERIFIED**

## Context

V3.1's exact duplicate guarantee is structural. The visual pipeline decodes to RGB
and ignores alpha/EXIF orientation.

The Forge research line was reported to define a versioned hash contract. The
corresponding Forge source was not present in this worktree, so this ADR cannot
state whether Forge used a domain-separation prefix in the preimage or a scheme
identifier stored beside the digest. Those alternatives are not interchangeable,
and this ADR does not guess between them.

## Current accepted contract

The current runtime contract is the **unversioned decoded-RGB SHA-256** scheme.

| Component | Current contract |
|---|---|
| Canonical input | Decoded RGB array, shape `(H,W,3)`, `uint8`, C-order, alpha dropped; no EXIF transpose or ICC transform applied by the hash function |
| Exact hash preimage | ASCII `f"{H}x{W}x3|"` followed by the canonical RGB bytes |
| Digest algorithm | SHA-256 |
| Stored digest field | `ObservationRecord.content_sha256`, 64 lowercase hexadecimal characters |
| Stored scheme identifier | **None** |
| Record schema version | `1.0`; this is the observation-record schema, **not** a hash-scheme identifier |
| Payload digest | Separately, SHA-256 of the exact received bytes in `payload_sha256` |

For documentary convenience only, this ADR calls the current scheme
`UNVERSIONED_DECODED_RGB_SHA256`. That label is **not serialized** and is not part
of the digest.

## Decision

1. Preserve the current preimage and digest exactly. Do not add a salt, domain tag,
   or version prefix now.
2. Do not add a `content_hash_scheme` field merely to make the record look
   versioned. The exact Forge design is unavailable.
3. Preserve existing `content_sha256` values as historical unversioned hashes. Do
   not recompute, migrate, or invalidate them silently.
4. Existing unversioned hashes may be compared with other existing unversioned
   hashes produced by this same canonical input and preimage.
5. A future scheme must be a new versioned contract with all of the following:
   - immutable scheme identifier;
   - exact canonical input definition;
   - exact preimage, including whether the identifier is a domain prefix or stored
     metadata;
   - digest algorithm;
   - migration and dual-read behavior;
   - explicit rule for historical unversioned hashes;
   - an allow-list of comparable scheme identifiers.
6. A future scheme may not silently reuse `content_sha256` as though it were the
   same scheme. Cross-scheme comparison is forbidden unless an explicit migration
   establishes equivalence.

## Required reconciliation before any scheme change

The Forge source, or an accepted replacement decision, must establish which of
these designs is intended:

- the scheme identifier is part of the hash preimage (domain separation); or
- the scheme identifier is stored alongside the digest and does not change the
  preimage.

Until then:

- the scheme identifier is **ABSENT**;
- no migration is defined;
- no cross-version comparison is authorized;
- ADR-004's versioned-hash aspect remains **OPEN** under U-10.

## Historical unversioned hashes

Historical hashes remain valid under the current contract. They must be labelled
as unversioned in audit prose if a future scheme is introduced. They may not be
compared to a versioned digest unless the future contract supplies a verified
migration.

## Consequences

- Same pixels across encodings collapse.
- RGBA alpha and EXIF orientation differences collapse (documented).
- Different acquisition ids with the same pixels are not merged; dependence is
  unknown.
- Near duplicates are never canonicalized.
- There is no current cross-version ambiguity because there is only one accepted
  scheme; this is not a claim that the scheme is future-proof.

## Verification

The implemented formula is independently checked in
`tests/test_rhan_atlas_wave1_observation.py::test_content_hash_matches_independent_formula`.
The observation contract and canonicalization tests remain unchanged. No code or
schema change accompanies this revision because no Forge version semantics were
available to implement without guessing.

## Rejected alternatives

- Hash original bytes (fails across encodings).
- Perceptual hash (not exact identity).
- Normalize with EXIF transpose (would diverge from encoder input).
- Guess a Forge domain prefix and invalidate all existing digests.
- Add an unowned scheme label without migration semantics.
- Treat `schema_version=1.0` as if it identified the hash scheme.

## Related records

- `04_OBSERVATION_AND_EVIDENCE/PROVENANCE_AND_DUPLICATES.md`
- `05_PROBABILISTIC_INFERENCE/IMPORTANCE_WEIGHTING.md` §3
- U-10 in `CONSISTENCY_REPORT.md`
