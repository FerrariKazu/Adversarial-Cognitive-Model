# Episodic Memory

**Status:** NORMATIVE · **Version:** 1.0

## Contents

Time-indexed records of what happened: observations, belief snapshots, decisions,
and their provenance. Episodic memory is the historical record, not a second
posterior.

## Contract

```
EpisodeRecord {
  episode_id, task, start_ns, end_ns,
  observation_ids[], belief_versions[], decision_ids[],
  outcome: {label, source, confidence} | null,
  provenance, retention_class
}
```

## Rules

- Append-only; corrections create a new record with `supersedes`.
- Retrieval by time, task, entity id, or provenance.
- Replaying an episode never creates new observations; it replays factors once.
- Deletion is governed by retention policy; deleted evidence cannot re-enter as a
  new witness.

## Use

Training data curation, audit, calibration outcome collection, and demonstration.
