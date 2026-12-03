# Wave 3 Traceability Map

**Status:** IMPLEMENTATION EVIDENCE · **Version:** 1.0 · **Date:** 2026-11-26

Wave 3 implements the visual measurement subsystem only: preprocessing, the
ViT-B/14-class adapter, FPN, deformable query decoder, typed heads,
`visual-ontology-v1`, validation-only calibration artifacts, and the
proposition-scoped factor compiler. It does not implement particle filtering,
importance weighting, FL-RBPF, UKF, smoothing, belief revision, decisions,
active perception, or training from later waves.

## Specification-to-code

| Specification | Implementation | Test evidence |
|---|---|---|
| `VISUAL_ENCODER.md` multi-scale layers 6/9/12 | `perception/encoder.py::DINOv2Backbone`, `FPN` | `test_fpn_has_three_scales_and_expected_channels`; real checkpoint adapter check |
| 1×1 lateral + 3×3 smoothing, strides 14/28/56 | `FPN` | `test_fpn_has_three_scales_and_expected_channels` |
| 64 object queries, 256-D, deformable attention | `QueryDecoder`, `DeformableAttention2D` | `test_query_decoder_returns_64_objects_and_one_scene_token` |
| 768-D backbone representation | `DINOv2Backbone.backbone_dim`; `FPN` input width check | real adapter shape `(1, 1369, 768)` |
| Encoder contract `encode(image_batch) -> VisualMeasurements` | `VisualEncoder.encode` | `test_encoder_contract_object_query_and_mask_dimensions` |
| Deterministic preprocessing and version | `PreprocessConfig`, `preprocess_image`, `preprocess_batch` | `test_preprocessing_is_deterministic_and_records_version` |
| Objectness is detection confidence, not existence | `heads.TypedHeads`, `DetectionMeasurements` | `test_objectness_is_not_an_existence_probability` |
| Box mean + log variance, valid boxes | `TypedHeads.box`, `box_log_variance` | encoder contract test |
| Soft mask `H/4 × W/4` | `TypedHeads.mask` | encoder contract test |
| Category/color/visibility/geometry heads | `TypedHeads` | encoder contract test |
| Object and scene tokens | `QueryDecoder`, `VisualMeasurements.scene_token` | query/encoder tests |
| No posterior or duplicate canonicalization | no such operation in `perception` encoder | `test_encoder_does_not_canonicalize_or_emit_posterior` |
| `visual-ontology-v1` closed vocabulary | `perception/ontology.py` | `test_ontology_is_versioned_and_rejects_unsupported_propositions` |
| Reject unsupported propositions | `require_compilable`, `UnsupportedProposition` | ontology and `entity_present` tests |
| Ontology version compatibility | `validate_ontology_version`; artifact/compiler checks | ontology test; uncalibrated/factor tests |
| Calibration fitted on validation only | `CalibrationArtifact.fit` | `test_calibration_fit_is_validation_only_and_reports_metrics` |
| NLL/Brier/ECE/reliability/class ECE | `evaluate_calibration` | metrics tests |
| Calibration serialization/loading | `CalibrationArtifact.save/load` | calibration round-trip test |
| Separate head artifacts | `default_calibration_artifacts`, `CalibrationRegistry` | `test_missing_labels_do_not_create_calibrated_heads` |
| Full categorical likelihood vectors | `FactorCompiler.compile_categorical` | `test_factor_likelihoods_are_normalized_and_preserve_provenance` |
| Binary LLR | `FactorCompiler.compile_binary_llr` | `test_binary_llr_is_defined_without_posterior_or_association_invention` |
| No raw softmax as likelihood | compiler requires a calibrated artifact and prior correction | uncalibrated test; factor test |
| Provenance/model versions | `CompilationResult`, `EvidenceFactor` fields | factor test |
| Neutral only with valid certificate | compiler + `validate_neutral_certificate` | `test_neutral_factors_require_valid_certificates` |
| No dependence-group invention | caller supplies `group_id`; compiler defaults `dependence_class=unknown` | factor tests |
| Geometry as distribution, not finite factor | `FactorCompiler.compile_geometry` | geometry/smoke tests |
| Missing-label behavior | uncalibrated artifacts and explicit reasons | missing-label test |
| No `entity_present` factor | `require_compilable` rejects it | `test_entity_present_is_rejected...` |
| Synthetic smoke only | TinyBackbone path | `test_synthetic_smoke_through_perception_subsystem` |

## Encoder identity

- DINOv2 ViT-B/14, LVD-142M pretrained, no registers.
- Checkpoint `dinov2_vitb14_pretrain.pth`, SHA-256
  `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`.
- Source: `https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth`.
- Licence: Apache 2.0.
- Preprocessing: `preprocess-v1-518-rgb-imagenet` (518×518, RGB, ImageNet
  mean/std, no implicit EXIF transpose).
- Real adapter check: layers 6/9/12 at `(1, 1369, 768)`, grid `(37, 37)`.
- No alternate encoder is silently substituted. Missing or wrong-hash
  checkpoints fail closed.

## Implemented heads

Objectness, box mean, box log-variance, soft mask, category, color family,
visibility, geometry log-variance, object token, and scene token. Objectness is
not existence. No existence head is implemented.

## Available and unavailable supervision

Available: sequence category; box/mask only where CO3D annotations are actually
present, which is not established by the current Stage 1B manifest. Unavailable:
camera identity, dense multi-object tracks, per-frame reliability, dependence
ground truth, color-family labels, and real visibility labels. Visibility
construction is synthetic-only. Those heads remain untrained or uncalibrated.

## Dataset and split

- CO3D v2 2023-11-30, CC BY-NC 4.0.
- Stage 1B manifest SHA-256
  `78d31aad2a3a1a9e7327bf49a7164531e0d5a5a165d5490ebf3ab43ad77b5f14`.
- 767 records; train 480/60 sequences, validation 160/20, test 127/20 excluded.
- Sequence overlap: zero. Frames are not treated as independent units.
- The local 1,145 JPEG count does not match the 767 manifest records; unresolved.
- No Stage 1C test, Stage 1D confirmatory data, or new acquisition is used.

## Calibration and evaluation

No real calibration artifact was fitted. The registry exposes explicit
`UNCALIBRATED` records for category, color, and visibility; category has sequence
labels but no fitted validation artifact; color lacks targets; visibility is
synthetic-only. The factor compiler emits no factor for those heads until a
validation-fitted artifact is supplied.

The G5 contract is `14_VALIDATION/WAVE_03_G5_EVALUATION.md`. The only source
thresholds are AP50 ≥ 0.70 and ECE ≤ 0.05 with Brier better than prior-only;
factor/mask/box/category/visibility proposals are not frozen. **G5 remains NOT
RUN.** Synthetic smoke tests establish contract behavior only.

## Explicit exclusions

No importance weighting, particle population management, production particle
filtering, FL-RBPF integration, UKF runtime inference, fixed-lag smoothing,
dependence sensitivity, belief revision, decision policy, active perception, or
later-wave training is implemented. The accepted probability model is unchanged.
