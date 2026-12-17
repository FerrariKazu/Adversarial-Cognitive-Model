# RHAN_M4A_FAILURE_ANALYSIS

## Known limitations / failure modes

- If state store (_states.pt) is missing, state restoration fails (get_state returns None); assessments still available.
- Missing metadata yields validity_status INVALID_INPUT but observation retained.
- Corrupted metadata (e.g., wrong view_point) propagates into novelty diffs; not auto-corrected.
- Duplicate observations are recorded, not suppressed; duplicate_of/original_evidence_id fields track lineage.
- Reordered observations produce different novelty similarity-to-previous but assessment remains deterministic.
- Signal normalization across checkpoints requires explicit calibration; raw NELBO magnitudes not compared without normalization.
- Future interfaces (semantic redundancy, complementarity, contradiction, calibration, allocation, correspondence, attribution) are unimplemented stubs.

## Non-failures

- No inference invariance failures (max diffs 0.0).
- No provenance failures in tested paths.