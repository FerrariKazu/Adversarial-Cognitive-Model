# World-State Memory

**Status:** NORMATIVE · **Version:** 1.0

## Contents

The latest belief snapshot and checkpoints, keyed by entity and belief version.
This is a cache/projection of the authoritative state, not a competing truth.

## Rules

- A world-state record is valid only for its `belief_version`.
- On restore, verify the checkpoint hash and replay factors after it.
- A stale world-state record is invalidated, not merged.
- Entity ids persist across sessions; re-identification is a hypothesis with
  provenance, not an automatic merge.
- World-state memory may be compacted, but the audit ledger remains.

## Re-identification

A re-identification adds a `same_entity` hypothesis and a `DependenceRecord` of
type `verified_identity` only if a certificate exists. Otherwise it is a
probabilistic association, never a hard merge.
