# Wave 3 — Visual Perception

**Status:** IMPLEMENTED (measurement subsystem) · **G5 NOT RUN** · **Version:** 1.1

## Deliverables

- ViT-B/14 multi-scale encoder wrapper.
- Detection, mask, object-query, scene-token heads.
- Typed heads: category, color, visibility, geometry variance.
- `visual-ontology-v1` compiler.
- Calibration artifacts for each head.

## Files

`rhan_atlas/perception/{encoder,heads,ontology,factor_compiler,calibration}.py`.

## Prerequisites

Wave 1 contracts; Wave 2 interfaces (no filter dependency).

## Data

Permitted CO3D development split only. No Stage 1C test, no Stage 1D
confirmatory, no new acquisition.

## Tests

Detection/mask metrics, factor calibration, I-01; ablation of each head.

## Acceptance

G5: held-out detection/factor thresholds (to be frozen on the domain).

**Implementation result (2026-11-26):** the encoder, heads, ontology, calibration
artifacts, and factor compiler are implemented and covered by 18 synthetic and
contract tests. The real DINOv2 ViT-B/14 checkpoint was identity-checked and its
adapter exercised. No real calibration artifact was fitted. The source-derived
AP50/ECE targets and the proposed factor thresholds are recorded in
`14_VALIDATION/WAVE_03_G5_EVALUATION.md`; the threshold proposal is not frozen.
**G5 remains NOT RUN** because the available supervision and held-out evaluation
are insufficient. No later-wave capability is implemented.

## Rollback

Freeze the encoder; use cached features for integration; do not change the
filter contract.
