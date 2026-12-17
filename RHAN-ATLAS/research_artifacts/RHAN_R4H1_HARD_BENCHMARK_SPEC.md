# R4h1 Hard Benchmark Specification

## Protocol
- Development data only.
- Candidate set = all sequences in the same category.
- Query is one frame from the query sequence and is absent from every candidate evidence set.
- Evidence for each candidate contains observations from that candidate's own sequence.
- Budgets: 1, 2, 4, 7.
- Composite identity key: `(sequence_id, frame_id)`.
- Bootstrap by sequence.

## Frame selection criteria (frozen for future use)
1. Camera metadata available: minimum geodesic rotation between query and every evidence frame >= 15°.
2. Camera metadata unavailable: minimum frame-index gap between query and every evidence frame >= 30.
3. Adjacent evidence frames must not be near-duplicates: geodesic rotation >= 10° or frame-index gap >= 15.
4. Query must be distinct from all evidence frames.
5. Candidate identities remain consistent across budgets.

## Methods
- A: single frozen DINOv2 observation.
- B: mean of observation embeddings.
- C: maximum similarity across stored observations.
- D: patch-level matching.
- E: append-only evidence-memory retrieval only if its scoring rule is genuinely distinct from C.

## Metrics
- MRR (reported as mAP), Recall@1, Recall@5, per-category results, sequence-bootstrap CIs, paired differences, per-sequence results, headroom.

## Status
Specified only. Not fully implemented or experimentally demonstrated because camera metadata is available for only one category.
