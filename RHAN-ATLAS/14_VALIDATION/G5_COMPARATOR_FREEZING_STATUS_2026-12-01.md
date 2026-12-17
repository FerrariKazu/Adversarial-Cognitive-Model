# G5 Comparator Freezing Status (2026-12-01)

**Status:** SPECIFICATION OWNER-APPROVED · IMPLEMENTATION AUDIT PENDING · NOT FROZEN
**Amendment:** ADR-016-AMD-001
**Companion:** `G5_COMPARATOR_SPECIFICATION_OPTION_B.md`

## Summary

| Comparator | Spec | Audit | Freeze |
|---|---|---|---|
| Co-primary A — prior-only (`rhan-prior-only-detector/v1`) | Frozen by construction (deterministic) | n/a | Not required (algorithm spec) |
| Co-primary B — DINOv2 prototype flexible | Owner-approved | Pending | NOT FROZEN (hashes to bind) |

## Co-primary A (prior-only)

- Implementation: `rhan_atlas/evaluation/prior_only.py`
- Implementation hash: `594efbd2…c2a0ec`
- Status: deterministic algorithm; no checkpoint; no freeze step needed beyond preregistration record.

## Co-primary B (DINOv2 prototype) — audit checklist

| Item | Requirement | Status |
|---|---|---|
| Exact feature-extraction procedure | Frozen backbone, patch-token extraction, unit normalization | to verify |
| Prototype construction from training data only | Per-category mean unit tile inside train-partition GT boxes; no validation/pilot/holdout leakage | to verify |
| Flexible proposal generation | 12×12 × 3 scales, greedy NMS to 64; deterministic slot order | to verify |
| Fixed proposal count of 64 | Contract-checked per frame (S-05) | to verify |
| No calibration / tuning / selection using outcomes | Training-free code path | to verify (by construction) |
| Complete config/source/checkpoint/artifact provenance | Config hash, source hash, backbone hash (`0b8b82f8…8c73`), prototype artifact hash | to bind when authorized |

## Binding schedule

Final comparator artifact hashes bound in the preregistration once the development dataset and
training population are authorized and frozen. Until then: specified but not frozen.

## Shared-backbone limitation (disclosed)

If RHAN also uses DINOv2 ViT-B/14, the two arms share encoder weights, weakening comparison
independence. Recorded as a limitation; mitigations require a new owner decision (not adopted).

## Status: NOT FROZEN. No acquisition, training, calibration, H-7, H-8, or confirmatory evaluation
performed.