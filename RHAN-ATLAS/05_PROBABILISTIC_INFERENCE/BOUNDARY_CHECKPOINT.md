# Lag Boundary Checkpoint

**Status:** NORMATIVE · **Version:** 1.0

## Semantics

`LagBoundaryCheckpoint` is the normalized **forward filtering** posterior at the
oldest epoch of the lag, written when the lag advances. It is a summary of evidence
already incorporated. It must never be multiplied into the posterior again.

## Contents

```
LagBoundaryCheckpoint {
  checkpoint_id: uuid
  epoch: int64
  particles: ParticleEnsemble   # weights normalized
  discrete: array               # assignments, existence, births/deaths
  continuous: array             # means + sqrt covariances
  categorical: array
  open_groups: OpenGroupSummary
  ancestry_ids: uint64[]
  model_versions: {encoder, factor, transition, ontology}
  schema_version: string
  parent_checkpoint_id: uuid | null
  content_sha256: hex64
}
```

## Advance rule

When epoch `t` is complete and the lag is full:
1. Write checkpoint for `τ = t - L + 1`.
2. Set the new forward boundary to that checkpoint.
3. Drop epochs `< τ` from the live lag.
4. Do **not** use the smoothed marginal at `τ` as the checkpoint.

## Restore

- Verify `content_sha256` and `schema_version`.
- Restore particle arrays, normalize weights (must already sum to 1 within
  `1e-12`), and verify the parent chain.
- On corruption: refuse to restore, emit `CHECKPOINT_CORRUPT`, and fall back to the
  last valid parent; never silently truncate.
- A restored checkpoint resumes from its epoch; factors after it are replayed from
  the audit ledger exactly once.

## Persistence

JSON header + npz arrays; atomic write (temp file + rename); fsync; retain the last
two checkpoints. `checkpoint_id` is content-addressed.
