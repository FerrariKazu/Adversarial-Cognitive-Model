# RHAN_M4A_PROVENANCE_AUDIT

## Coverage

- Evidence ID: yes (ledger).
- Source scene/frame/view: yes.
- Exact input hash: yes (input_hash).
- Model and preprocessing hashes: yes (checkpoint_hash, preprocessing_version).
- Viewpoint metadata: yes.
- Timestamp/frame index: yes.
- Evidence status: yes.
- Update history: update_result_metadata.
- State snapshot references: state_before_ref, state_after_ref.
- Assessment records: assessment_id, evidence_id, supporting_refs, computation_version.

## Replay

Deterministic replay tested: reconstruct evidence history, retrieve assessment records, compare recorded vs reconstructed. Missing/duplicate/reordered/corrupted metadata handled (validity flags, not deletion).

## Limitations

- A provenance reference is not a causal explanation of individual slot features.
- State refs require the saved state store (_states.pt) for restoration.