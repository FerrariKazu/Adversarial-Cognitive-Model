# RHAN-ATLAS — R4f-B Execution Report

**Date:** December 2, 2026
**Verdict:** READY_FOR_R4F_C

## Summary

R4f-B population acquisition and experimental qualification completed.

- Object identity qualification: documented (RHAN_R4F_B_OBJECT_GROUP_INVENTORY.json).
- Group-disjoint populations: development 150, fresh model-selection 46, replacement replication 45 (sealed).
- Acquisition: 46 sequences / 368 frames, all verified (0 failures, 0 CRC mismatches, 0 decode failures).
- Replication partition: sealed, 0 images materialised.
- Criteria: versioned amendment with C6 non-gating/deferred (RHAN_R4F_B_EVALUATION_CRITERIA.json).
- Hardware: all limits satisfied on RTX 4060 (VRAM 0.18 GB peak, train ~6.2 min projected for 800 frames x12 epochs, eval ~0.08 min).
- Tests: 17 passed.

## Documented limitations

- bowl subset-group limitation (3 groups total; 1 available for fresh MS).
- Physical-object independence not established; use subset_group_disjoint.
- C6 genuine contradiction understanding NOT ASSESSED.

## Next step (R4f-C)

Matched experiment A (direct scatter) / B (no-canvas) / D (gated canvas) / E (EvidenceMemoryModel), 3 seeds, fresh model-selection population, C1-C5, C7, C8 under amended scope. Replication only after candidate freeze.
