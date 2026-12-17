# R4h0 Evidence Memory Design

## Implementation
- `scripts/r4h0_evidence_memory.py`
- Immutable `EvidenceRecord` dataclass (frozen).
- Append-only `ObjectEvidenceState`.

## Preserved fields
- record_id
- source_sequence_id
- source_frame_id
- timestamp
- view
- crop_box
- spatial_coords
- mask_ref
- feature_vector
- feature_map_shape
- feature_hash
- model_version
- preprocessing_version
- quality
- candidate_id
- duplicate / duplicate_of / independent

## Key
- Composite identity key: `(source_sequence_id, source_frame_id, view)`.

## Behavior
- Records are never modified after append.
- Duplicate detection uses feature hash or composite key.
- Duplicates are retained and marked `duplicate=True`, `independent=False`.
- Conflicting candidate support is retained in a separate conflict list.
- Derived statistics are recomputed from retained records.
- Deterministic reconstruction preserves record order and flags.

## No learned parameters
This module contains no training, embeddings, projections, or thresholds. It is retention and provenance only.
