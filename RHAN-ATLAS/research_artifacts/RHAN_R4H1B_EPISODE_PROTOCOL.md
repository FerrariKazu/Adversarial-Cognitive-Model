# R4h1b Episode Protocol

## Scope
Banana-only. No cross-category generalization claim. No neural training.

## Eligibility
Only sequences marked `eligible: true` in `RHAN_R4H1B_POPULATION_AUDIT.json`.
(As of this audit: 0 eligible; see final decision.)

## Frame ordering
Frames are ordered by official `frame_timestamp` ascending.

## Query/evidence separation
- Query frame must be distinct from every evidence frame.
- All evidence observations must precede the query in timestamp order.
- Query must be from a later temporal portion than all evidence.

## Viewpoint separation
Camera-pose geodesic rotation:
```
angle = arccos(clamp((trace(R1.T @ R2) - 1) / 2, -1, 1))
```
- Minimum query-to-evidence rotation >= 15° (when camera metadata available).
- Adjacent evidence frames must have rotation >= 10° OR frame-index gap >= 15.
- Raw Euler angles are never compared.

## Evidence selection (frozen, deterministic, score-free)
1. Take usable frames (mask + timestamp + pose available) in timestamp order.
2. Select a query frame from the later portion such that its minimum rotation to all
   earlier frames is >= 15° (prefer the earliest such from the end; fallback to last frame).
3. Greedily select up to 7 earlier frames maximizing minimum pairwise rotation,
   enforcing the 10° evidence-pair threshold, preserving chronological order.
4. Form nested evidence sets of sizes 1, 2, 4, 7 by prefix of the selected list.
5. Record minimum query-to-support rotation, temporal span, and frame indices.

## Retrieval task (specified, not yet runnable)
- Candidates: all eligible same-category sequences.
- Each candidate carries its own evidence memory at the same budget.
- Correct answer: query's source sequence (sequence-level identity only).
- Composite keys: `(sequence_id, frame_id)`.
- No query frame in its own candidate evidence.
- Budgets: 1, 2, 4, 7.

## Baselines (specified)
A single-observation frozen DINOv2; B mean aggregation; C max similarity; D patch-level;
E append-only evidence memory (provenance-preserving implementation of C).

## Conditions
Condition 1 mask-assisted; Condition 2 mask-free. Reported separately.

## Metrics
mAP (equals MRR with one relevant candidate), Recall@1, Recall@5, per-sequence results,
paired sequence-level bootstrap (10,000 resamples), viewpoint/temporal separation distributions,
minimum detectable effects.

## Status
Specified and frozen. Not experimentally demonstrated because 0 eligible sequences.
