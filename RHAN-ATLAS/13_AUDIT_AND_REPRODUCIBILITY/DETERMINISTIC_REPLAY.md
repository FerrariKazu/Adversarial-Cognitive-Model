# Deterministic Replay

**Status:** NORMATIVE · **Version:** 1.0

## Replay contract

Given the same observation records, config, model artifacts, seed, and audit log,
replay produces bit-identical belief versions and decisions (or a documented
tolerance for GPU non-determinism).

## Procedure

1. Verify the audit hash chain.
2. Restore the earliest needed checkpoint (hash + schema verified).
3. Re-apply factors after the checkpoint exactly once, in canonical order.
4. Re-run resampling with the recorded draws/seed.
5. Re-run MH with the recorded proposals and accept/reject decisions.
6. Compare belief snapshots and decisions to the recorded hashes.

## Divergence

| Cause | Handling |
|---|---|
| Missing factor | `REPLAY_INCOMPLETE`; list missing ids |
| Extra factor | `REPLAY_MISMATCH`; refuse to merge |
| Different model artifact | `ARTIFACT_MISMATCH`; refuse unless explicitly allowed |
| GPU nondeterminism | Compare within declared tolerance; report |
| Clock change | Capture timestamps are inputs; replay uses them, not wall clock |

## Non-replayable components

- Human escalation outcomes.
- External sensor availability.
- Wall-clock budget decisions.
These are recorded as inputs; replay uses the record, not a fresh decision.
