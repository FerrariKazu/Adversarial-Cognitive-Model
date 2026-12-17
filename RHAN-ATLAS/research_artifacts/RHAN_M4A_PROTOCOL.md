# RHAN_M4A_PROTOCOL

## Purpose

Implement and verify a deterministic, non-intervening evidence-assessment layer around the existing pretrained MulMON system. M4-A turns M3 quality/novelty/computation findings into an operational, auditable assessment component. Not an autonomous admission controller or new learned architecture.

## Hard boundaries

- No neural training, fine-tuning, checkpoint modification.
- No learned admission/evidence-selection controller.
- No automatic observation rejection, duplicate-update suppression.
- No changes to MulMON recurrence or inference.
- No canonical RHAN architecture/ADR/16-ambition changes.
- No G5 holdout or R4f-C1 replication access.
- No modification of historical R4/M1/M2/M3 artifacts.
- No Git commits.
- CLEVR-MV and CLEVR-Aug only (exploratory dev/verification; no fresh independent validation claim).

## Assessment architecture

Four independent dimensions: A Observation quality, B Observation novelty, C Estimated contribution, D Recurrent computation. Each recorded separately. No scalar collapse. No automatic thresholds.

## Evidence record integration

Existing append-only EvidenceLedger (MulMON_REPRODUCTION/evidence_ledger.py). Every observation receives a permanent record with provenance. Low-quality/redundant observations retained. Assessment never modifies MulMON inputs or recurrent state.

## Assessment output

Structured assessment object per observation with quality/novelty/contribution/computation. Each field: measurement, method, available_metadata, validity_status, confidence/uncertainty limitations, supporting_refs, computation_version.

## Prediction invariance

MulMON baseline vs MulMON+M4A must produce numerically identical latent states, query reconstructions, query segmentations, refinement counts, observation order. Verified on 5 CLEVR-Aug scenes (max diffs 0.0).

## Validation

Signal consistency within datasets; novelty descriptors represent viewpoint/visual differences; complete provenance; recurrent computation separated from evidence acquisition; offline counterfactual contribution referenced without leaking query labels online; deterministic assessment under fixed inputs.

## Deterministic replay and audit

Reconstruct evidence history, inspect all observations, identify processed/duplicated, retrieve assessment records, restore prior recurrent state, replay observations under controlled RNG, compare recorded vs reconstructed state. Tests for missing, duplicate, reordered, corrupted metadata.

## Future research interfaces (stubs only)

SemanticRedundancyEstimator, ComplementarityEstimator, ContradictionDetector, UncertaintyCalibration, ComputationAllocationPolicy, ObjectSlotCorrespondence, EvidenceToBeliefAttribution. Not implemented.

## Deliverables

See task list; all under project root. Code: MulMON_REPRODUCTION/m4a_assessment.py (+ scripts/ copy). Tests: tests/test_m4a_assessment.py, tests/test_rhan_m4a_assets.py.