# Contradiction Revision Reference Example

**Status:** ILLUSTRATION · **Version:** 1.0

## Setup

Prior odds 1.0. `E1` supports `H` with `ℓ1=+1.5`; `E2` opposes with `ℓ2=-1.2`.
They are independent.

## Posterior

`ℓ = 0.3` → `P(H)=0.574`. The conflict is retained: the factors disagree, and the
posterior is not forced to a confident value.

## New evidence

`E3` is a high-quality observation with `ℓ3=+2.0`. The posterior becomes
`ℓ=2.3` → `P(H)=0.909`. `E2` is not deleted; the conflict record is updated with
`resolution=resolved_by_new_evidence` only if `E3` addresses the same proposition
and its certificate is valid.

## Alternative: correction

If `E1` is found to be a mislabeled observation, it is marked `superseded` and a
replacement factor is applied. The posterior is recomputed from the checkpoint plus
the affected replay; the old likelihood is not subtracted numerically.

## Abstention

If the conflict severity exceeds the threshold and no new evidence is available,
the output is `ABSTAIN` with `conflict_ids` and `evidence_sufficiency=INSUFFICIENT`.

## Test

I-06/I-07: assert the conflict record exists, the posterior is not forced to 0/1,
and abstention triggers at the configured severity. A revision must not delete the
old factor from the audit ledger.
