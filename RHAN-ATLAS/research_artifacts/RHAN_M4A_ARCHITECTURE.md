# RHAN_M4A_ARCHITECTURE

## Components

- `AssessmentLayer` (MulMON_REPRODUCTION/m4a_assessment.py): non-intervening sidecar. `assess(obs, previous_obs)` returns `AssessmentRecord`. `assess_with_ledger(...)` appends to EvidenceLedger then assesses.
- Dimension builders: `build_quality`, `build_novelty`, `build_contribution`, `build_computation`.
- `EvidenceLedger` (existing, M2): append-only evidence storage with state refs, input hashes, provenance.
- `DuplicateDetector` (existing, M2): exact input-hash duplicate detection.
- `SignalNormalizer`: per checkpoint+dataset calibration (z-score).
- `verify_invariance`: compares baseline vs assessed outputs.
- `replay_assessments`: deterministic replay from ledger.
- Future interface stubs (7 classes, NotImplementedError).

## Data flow

Observation arrives -> input_hash computed -> EvidenceLedger.append (permanent retention) -> AssessmentLayer.assess (reads obs + previous_obs, no mutation) -> AssessmentRecord stored in AssessmentLayer (append-only). MulMON model state is never touched by assessment.

## Non-intervention guarantees

- AssessmentLayer never writes to model parameters, latent state, inputs, or RNG.
- No observation is rejected, suppressed, or deferred.
- Low-quality/redundant observations retained.
- No thresholds that accept/reject.

## Provenance

Every assessment record carries evidence_id, source_scene_id, source_view_id, input_hash, checkpoint_hash, preprocessing_version, computation_version, supporting_refs. State refs point into ledger's state store.