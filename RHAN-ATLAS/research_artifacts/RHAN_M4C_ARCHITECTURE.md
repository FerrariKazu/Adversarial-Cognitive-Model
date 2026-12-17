# RHAN_M4C_ARCHITECTURE

## Components

- Canonical module: `MulMON_REPRODUCTION/m4c_graph.py` (aliases: evidence_graph.py, evidence_relationship_graph.py, m4c_evidence_graph.py, m4c.py).
- Graph classes: `EvidenceGraph`, `GraphNode`, `GraphEdge`.
- Builder: `build_graph_from_sources(...)`.
- Integrates `EvidenceLedger`, `m4a_assessment.AssessmentLayer`, and RHAN_M4B_COUNTERFACTUAL_RESULTS.json by reference.

## Node types

ObservationNode, EvidenceAssessmentNode, StateSnapshotNode, StateUpdateNode, CounterfactualEvaluationNode, PairInteractionNode.

## Edge types

RECEIVED_AS, ASSESSED_BY, EXACT_DUPLICATE_OF, VIEWPOINT_SIMILAR_TO, VIEWPOINT_DIFFERENT_FROM, APPEARANCE_SIMILAR_TO, PROCESSED_BY, UPDATED_STATE, STATE_PRECEDES, COUNTERFACTUAL_GAIN_OBSERVED, SUBADDITIVE_INTERACTION_OBSERVED, REGION_IMPROVEMENT_OBSERVED.

## Availability

Every edge is labeled online or offline. Offline counterfactual relationships are never treated as online assessment inputs.

## Invariance

Graph construction does not modify MulMON inputs, observation order, RNG state, latent states, query reconstructions, segmentations, or update counts. Source evidence records are not modified.