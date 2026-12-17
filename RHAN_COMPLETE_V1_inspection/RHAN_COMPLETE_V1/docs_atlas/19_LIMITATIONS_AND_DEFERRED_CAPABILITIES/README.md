# 19 — Limitations and Deferred Capabilities

## Status
Everything implemented and tested on synthetic fixture on CPU. Nothing trained on real data. No
scientific gate run on real data; none passed.

## Open blockers (BLOCKERS.md)
- Stage 1B spec: promoted to project spec stage1b-v1; true external compatibility unverified.
- Encoder weight hash (B-001/B-005).
- Dataset terms (B-003/B-004).
- Real language model for controller (B-010).
- Action-labelled data (B-006).
- Causal closed-space limits (B-011).

## Blocked gates
G6 (B-006), G8 (B-010), G9 (B-011,B-006), G10 (B-001,B-009 in docs; code removed after
promotion). G11 thresholds proposed, unapproved.

## Not wired
Sealed-test evaluation for G1–G9 and G11. G10 only via command line.

## Known staleness
docs/SCIENTIFIC_GATES.md still lists G10 requires B-001,B-009; code removed them. Update docs.
