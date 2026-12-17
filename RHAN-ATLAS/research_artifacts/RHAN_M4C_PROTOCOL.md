# RHAN_M4C_PROTOCOL

## Purpose

Organize RHAN's existing evidence records, assessments, recurrent state updates, and offline counterfactual evaluations into an explicit, traceable, deterministic evidence relationship graph (M4-C). This is software infrastructure only: no training, no controller, no architecture changes.

## Hard boundaries

- No neural training, fine-tuning, checkpoint modification.
- No learned evidence-admission controller.
- No automatic observation rejection or duplicate suppression.
- No MulMON recurrence or inference changes.
- No canonical RHAN architecture, ADR, or 16-ambition changes.
- No modification of historical M4-A/M4-B artifacts.
- No G5 holdout or R4f-C1 replication access.
- No Git commits.

## Graph architecture

Node types: ObservationNode, EvidenceAssessmentNode, StateSnapshotNode, StateUpdateNode, CounterfactualEvaluationNode, PairInteractionNode.

Edge types: RECEIVED_AS, ASSESSED_BY, EXACT_DUPLICATE_OF, VIEWPOINT_SIMILAR_TO, VIEWPOINT_DIFFERENT_FROM, APPEARANCE_SIMILAR_TO, PROCESSED_BY, UPDATED_STATE, STATE_PRECEDES, COUNTERFACTUAL_GAIN_OBSERVED, SUBADDITIVE_INTERACTION_OBSERVED, REGION_IMPROVEMENT_OBSERVED.

Each node has immutable id, type, source ref, creation event, checkpoint/preprocessing versions, validity, provenance. Each edge has source/destination, measurement, calculation method, event order, validity, artifact refs, availability (online/offline), confidence limitations.

## Online vs offline

Online: received observations, input hashes, viewpoint metadata, measured image differences, quality measurements, state updates, exact duplicates, processing history. Offline: held-out query improvement, marginal contribution, pairwise interactions, region-level improvement, counterfactual omission. Offline results never enter online assessment.

## Reconstruction and integrity

Graph is reconstructable from source records. Tests cover stable ids, deterministic reconstruction, referential integrity, orphan detection, invalid edge detection, reordered inputs, duplicate events, serialization/restoration, historical preservation.

## Decision

EVIDENCE_RELATION_GRAPH_VERIFIED