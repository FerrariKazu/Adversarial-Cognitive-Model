# R4h0 Benchmark Specification

## Task
Sequential evidence accumulation for object identity retrieval. Given a query observation of a known object instance, rank candidate object sequences by similarity to accumulated evidence from prior observations of the same instance.

## Data and split
- Development partition only: `data/r4g_cache/train`.
- 96 sequences with at least 8 cached frames.
- 10 categories; 9-10 sequences per category.
- Query frame is the last frame of each sequence.
- Evidence frames are the first N frames of each candidate sequence.
- Candidates are all sequences in the same category.
- Composite identity key: `(sequence_id, frame_id)`.

## Evidence budgets
- 1, 2, 4, and 7 observations.
- Query frame is distinct from all evidence frames.
- Evidence frames precede the query frame within each sequence.

## Methods
1. A_single: frozen DINOv2 single observation (first evidence frame).
2. B_mean: mean aggregation of evidence frame vectors.
3. C_best_individual: best single evidence frame.
4. D_max_similarity: maximum similarity over stored evidence frames.
5. E_patch: patch-level matching over visible patches.
6. F_evidence_memory: append-only evidence memory; scoring over independent retained records.

## Metrics
- mAP (mean reciprocal rank over queries).
- Recall@1 and Recall@5.
- Per-category mAP, Recall@1, Recall@5.
- 95% bootstrap CI over sequences (10,000 resamples).
- Paired sequence-level bootstrap differences versus A_single for budgets > 1.

## Diagnostics
- Novelty, redundancy, frame span, and query-patch coverage.

## Boundaries
- No training, no learned parameters, no checkpoint tuning.
- Development data only; no independent validation claim.
