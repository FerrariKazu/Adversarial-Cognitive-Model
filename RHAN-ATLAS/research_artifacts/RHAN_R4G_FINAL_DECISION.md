# RHAN-ATLAS R4g Final Decision

## NO_CANDIDATE

### Criteria

- independent_advantage_vs_B0: **FAIL**
- semantic_not_collapsed: **FAIL**
- unique_evidence_preserved: **FAIL**
- no_collapse: **PASS**
- multi_view_gt_single: **FAIL**
- engineering_gates: **FAIL**

### Primary evidence

- B2_semantic: independent delta mAP -0.1429 (all-seed positive CI: False).
- B3_instance: independent delta mAP -0.1579 (all-seed positive CI: False).
- B4_copypaste: independent delta mAP -0.0755 (all-seed positive CI: False).
- Strongest frozen baseline on independent: B0_frozen (0.9510 mAP).

### Interpretation

No learned object-centric variant beat frozen DINOv2 with a CI-supported advantage on the independent population. R4g does not produce a candidate. Historical R4b/R4c/R4d/R4f-C1 results are untouched.

### Boundaries

- Replication remains sealed; the G5 holdout was not accessed.
- No Git commit was made; all artifacts are new files.
- CO3D 10-category scope; sequence-level identity; frozen backbone.
