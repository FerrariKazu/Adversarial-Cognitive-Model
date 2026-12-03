# Belief Revision

**Status:** NORMATIVE · **Version:** 1.0

## Triggers

1. A new observation batch (new acquisition).
2. A computation refinement that produces a new factor from an existing
   observation (no new independent witness).
3. A memory re-identification that adds a verified relation.
4. A correction record that supersedes a prior observation.

## Rules

- Revision applies the new factors exactly once.
- Existing factors are not re-applied; the ledger is checked by factor id and
  content hash.
- If a new factor contradicts an existing factor, a `ConflictRecord` is created;
  the posterior is not forced to a single mode.
- If a correction supersedes an observation, the old factor is marked
  `superseded` and the new factor is applied; the posterior is recomputed from the
  last checkpoint plus the affected replay, not by subtracting the old likelihood
  numerically (which is unstable).
- A revision may lower confidence; it must not be suppressed to preserve a prior
  decision.

## Replay semantics

For a correction at epoch `τ`:
1. Restore the checkpoint at or before `τ`.
2. Replay factors `(τ, t]` from the ledger, excluding superseded ids and
   including replacements.
3. Produce a new belief version; the old version remains in audit history.

## Prohibited

- Editing a belief snapshot in place.
- Deleting the old factor from the audit ledger.
- Treating a refinement as an independent observation.
- Using future smoothed marginals to revise a past decision retroactively.
