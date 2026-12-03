# Wave 8 — Memory and Continual Learning

**Status:** PLANNING TARGET · **Version:** 1.0

## Deliverables

- Episodic, semantic, world-state, procedural, uncertainty/provenance stores.
- Versioning, expiration, consolidation, invalidation, rollback.
- Replay without re-counting evidence.
- Drift monitors.

## Files

`rhan_atlas/memory/{episodic,semantic,world_state,procedural,uncertainty,
consolidation}.py`.

## Prerequisites

Wave 5; audit ledger.

## Tests

Replay does not double count; stale world state invalidated; semantic conflict
retained; rollback; deletion not resurrected.

## Acceptance

Memory gate: all five stores round-trip; replay equality; no evidence duplication.

## Rollback

Disable semantic/procedural updates; episodic + audit remain.
