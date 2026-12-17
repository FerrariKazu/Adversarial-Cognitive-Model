# R4h1 Baseline Forensic Audit

## Method equivalence
In `scripts/r4h0_baselines.py`, `C_best_individual`, `D_max_similarity`, and `F_evidence_memory` are mathematically identical on the development split:
- C: `max(cos(q, v) for v in evidence_vectors)`
- D: identical expression.
- F: append-only memory retains all frames as independent records (no duplicates in this data), then takes `max(cos(q, v))`.

Therefore they are not three distinct algorithms. Distinct methods are:
- A_single: one observation.
- B_mean: mean aggregation.
- C/D/F (max similarity): best single observation.
- E_patch: patch-level matching.

## F evidence-memory scoring
The current F implementation:
- Appends every retained frame as an independent record.
- Does not aggregate evidence.
- Does not account for redundancy.
- Does not account for evidence quality.
- Maintains no evolving object-level belief.
- Scores by maximum similarity over retained records.

Thus the current memory implementation is a provenance-preserving store with max-similarity retrieval, not a distinct evidence-accumulation algorithm.

## Metric definition
The reported mAP is mean reciprocal rank (MRR), not standard multi-relevant AP. Each query has exactly one relevant candidate identity among same-category candidates, so AP = 1/rank = reciprocal rank. Candidate set = all sequences in the same category; positive = the query's own sequence.

## Deep immutability
`EvidenceRecord` is a frozen dataclass. Feature vectors are stored as tuples of Python floats, not NumPy arrays. External mutation of the input array does not affect the record. Nested metadata is frozen into tuples. Hashes remain stable. Reconstruction preserves values. The implementation is deeply immutable for the tested representations.
