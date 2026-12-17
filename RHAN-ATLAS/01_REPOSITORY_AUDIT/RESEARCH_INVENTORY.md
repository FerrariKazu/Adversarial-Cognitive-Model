# Research Inventory

**Status:** HISTORICAL · **Version:** 1.0
**Grounding rule:** every number below was read from the named package; none is
inferred from a filename.

## Established results

| Package | Finding | Evidence location |
|---|---|---|
| Stage 1C | RHAN 0.8933 vs mean-feature LR 0.9100; paired diff −0.0167, 95% CI [−0.0433, +0.0067], p=0.194. **Advantage not supported.** No secondary comparison survived Holm. | `research/stage1c_scientific_closeout_v1/README.md` |
| Evidence System V2 | On a benchmark requiring evidence aggregation, no structured architecture beat mean-feature LR; ablations null/favourable; recurrent state actively harmful. | `research/rhan_evidence_system_v2_validation/README.md` |
| V3 | Belief supervision did not establish a general belief-state advantage; reference-posterior corrections retract specific claims. | `research/rhan_v3_grounded_evidence/` |
| V3.1 | Exact duplicate invariance TV 0.00000 bitwise (baseline 0.033); verified-untrusted TV 0.00000 (baseline 0.474). Grouping improves hc CE 0.583→0.460. K=2 mixture rejected. Confirmatory family 3/3 at Holm p=0.0234. | `research/rhan_v3_1_structural_evidence/FINAL_RESEARCH_DECISION.md` |
| Visual validity V1 | Native single-view val acc 1.000 (ceiling); stress 0.9667. ICC 0.120 (p=.022) → −0.060 after visual controls. Duplicate-injection naive TV 0.0076 vs canonical 0.0000. Order invariance 1.5e-8. 18.4% filename/annotation frame mismatch. Pose only banana (378/1145); `camera_name` null everywhere. | `research/rhan_visual_evidence_validity_v1/docs/README.md` |
| Stage 1D | **CONDITIONALLY READY.** Design/preregistration only; no confirmatory training or test evaluation. | `research/stage1d_design_closure_v1/README.md` |
| M2 | Non-confirmatory pilot; no confirmatory claim. | `research/stage1d_m2_*` |
| CO3D | Object-centric sequences; 3 categories in the validity study; no camera identity; sparse pose. | `research/rhan_visual_evidence_validity_v1/docs/VISUAL_PROVENANCE_AUDIT.md` |

## Constraints carried into the blueprint

1. Exact-duplicate and verified-untrusted guarantees are structural and hold only
   under their stated preconditions.
2. Provenance grouping helps only when provenance is present and valid.
3. Dependence signal is weak and disappears after visual controls; do not build a
   dependence detector on similarity.
4. Complementarity was not measurable; the learned mixture failed.
5. Calibration was not established; ECE improvements were side effects.
6. Stage 1C test data is exposed; it cannot serve as an untouched holdout.
7. Stage 1D confirmatory data must not be touched by this blueprint.

## Claims that must not be made

RHAN superiority over mean-feature aggregation; general dependence detection;
learned reliability; complementarity recognition; calibrated uncertainty;
causal validity; near-duplicate identity.
