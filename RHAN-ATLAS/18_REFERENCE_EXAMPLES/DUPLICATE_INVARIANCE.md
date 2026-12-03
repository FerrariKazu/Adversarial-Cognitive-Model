# Duplicate Invariance Reference Example

**Status:** ILLUSTRATION / structural proof · **Version:** 1.0

## Claim

Adding an exact duplicate observation leaves the factor set and the posterior
bitwise unchanged.

## Proof sketch

Let `O` be an observation with canonical hash `h`. A second record `O'` has
`content_sha256(O')=h` and the same `acquisition_id` (retransmission) or a
different one (independent capture).

1. **Retransmission:** canonicalization marks `O'` as `duplicate_of O`, rank 1. It
   produces no factor. The factor set is unchanged, so every particle weight is
   multiplied by the same constant (1), and normalization is unchanged.
2. **Independent capture, same pixels:** both records are kept, but
   `dependence=unknown`. The update applies one joint group with the same
   likelihood as the single record under the conservative choice, and reports a
   sensitivity band. It does **not** multiply two independent factors. If the
   verified relation is "same pixels, same source", the group likelihood equals the
   single-factor likelihood.
3. **Duplicate of a factor already applied:** the applied-id ledger rejects a
   second application.

Therefore `log w_t^{(k)}` changes by the same additive constant for all `k`, and
the normalized posterior is unchanged.

## Test

P-01: start with 5 observations, insert a byte-identical copy under a new filename
and a new observation id, run the batch, compare:
- factor ids set;
- log weights;
- normalized weights;
- belief snapshot hash.

Expected: all equal bitwise. A failure means canonicalization or the applied-id
ledger is wrong.

## Caveats

- This is decoded-pixel identity, not perceptual identity.
- Alpha/EXIF differences are normalized away and therefore collapse.
- Different pixels are never treated as duplicates.
