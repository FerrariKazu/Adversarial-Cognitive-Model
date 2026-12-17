# G5 Candidate Checkpoint Hash Reconciliation

**Date:** 2026-12-05
**Scope:** Diagnostic only. No checkpoint modified, no artifact re-frozen, no Git commit.

## Discrepancy
- Historical artifact `RHAN-ATLAS/14_VALIDATION/G5_RHAN_TRAINING_RESULTS.json` records
  `checkpoint.content_hash = 1126ed94032f169cf14bb6e5d55b92ad8279fbcb7b038d48724d7aa091d90a80`
  for `checkpoints/rhan_head_trained.pt`.
- On-disk file `checkpoints/rhan_head_trained.pt` hashes to
  `fb3620e20a174adeabf528746db5b3e0f70a180eed76cafdc0c1d1bc8eff27ab`.
- The frozen calibration artifact (`G5_CALIBRATION_ARTIFACT_FROZEN.json`) and the
  owner decision record cite the on-disk hash `fb3620e2…`.

## Search performed
- Searched the entire repository (excluding `.agent/`) for the string `1126ed94`; it
  appears only in validation documentation, never in a checkpoint file.
- Searched all `.pt` files under `/home`, `/tmp`, `/opt`, `/root`: 295 files; none
  hashes to `1126ed94…`. The only `rhan_head_trained.pt` is the on-disk copy.
- Git does not track `checkpoints/rhan_head_trained.pt` (gitignored), so no prior
  revision is recoverable from history.
- Re-saving the loaded checkpoint with the current torch (2.9.1+cu128) produces a
  *different* hash (`7b419dba…`), confirming torch serialization is not byte-stable
  across versions / save paths.

## Functional verification of the on-disk artifact
- Architecture: `QueryDetectorHead`-compatible state dict, 64 queries, token_dim 768,
  d_model 128, 2 transformer layers.
- Parameter count: 504837 (matches `G5_RHAN_TRAINING_RESULTS.json` `head.parameters`).
- Reloads cleanly with `torch.load(..., weights_only=True)`.

## Conclusion
The historical hash `1126ed94…` is **not reproducible on disk** and is treated as a
stale / serialization-version-dependent value, not a distinct model. The on-disk file
`fb3620e2…` is the authoritative candidate checkpoint and is already recorded as
such in `G5_CALIBRATION_ARTIFACT_FROZEN.json` and the owner decision record.

## Recommended action
- Treat `fb3620e20a174adeabf528746db5b3e0f70a180eed76cafdc0c1d1bc8eff27ab` as
  the candidate checkpoint hash for all G5 purposes.
- Optionally amend `G5_RHAN_TRAINING_RESULTS.json` to replace the stale hash with the
  on-disk hash and note the serialization non-determinism; this is a documentation
  correction, not a model change. Left as a follow-up; not performed here to avoid
  touching historical artifacts without owner sign-off.

## No changes made
- No checkpoint file modified.
- No frozen artifact modified.
- No Git commit.
