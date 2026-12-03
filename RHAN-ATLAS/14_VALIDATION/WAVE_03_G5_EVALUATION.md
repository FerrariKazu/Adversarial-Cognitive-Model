# Wave 3 G5 Evaluation Contract

**Status:** PROPOSED — **G5 NOT RUN** · **Contract:** `g5-eval-v1` ·
**Threshold proposal:** `g5-threshold-proposal-v1` · **Date:** 2026-11-26

This contract defines how a future G5 evaluation will be run. It does not claim
that any G5 threshold was met. The architecture smoke test is not a G5 result.

## 1. Implementation identity

| Item | Frozen value |
|---|---|
| Backbone | DINOv2 ViT-B/14, LVD-142M pretrained, no registers |
| Checkpoint | `dinov2_vitb14_pretrain.pth` |
| Checkpoint SHA-256 | `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73` |
| Checkpoint source | `https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth` |
| Code source | `facebookresearch/dinov2`, local hub revision used for verification |
| Licence | Apache License 2.0 (code and model weights) |
| Backbone width | 768 |
| Intermediate layers | 6, 9, 12 (public 1-based labels; zero-based DINOv2 blocks 5, 8, 11) |
| FPN | 1×1 lateral + 3×3 smoothing, levels at strides 14/28/56 |
| Query decoder | 64 object queries, 256-D, deformable multi-level attention |
| Object representation | 256-D |
| Scene representation | 256-D, context only |
| Preprocessing | `preprocess-v1-518-rgb-imagenet`: resize 518×518, RGB, ImageNet mean/std, no implicit EXIF transpose |
| Encoder version | `wave3-visual-encoder-v1` |
| Ontology | `visual-ontology-v1` |

The real checkpoint was loaded locally and its adapter was exercised on a
518×518 input. Layers 6/9/12 returned shape `(1, 1369, 768)` with a `(37, 37)`
grid. This verifies adapter identity and tensor shape only; it is not detection or
factor accuracy.

## 2. Data and split

- Dataset: CO3D v2, 2023-11-30 release, object-centric sequences.
- Licence: **CC BY-NC 4.0**. Institutional approval does not change the licence.
- Permitted material: Stage 1B/Stage 1C *development* records only. Wave 3 does
  not access Stage 1C test data, Stage 1D confirmatory data, or any new dataset.
- Available manifest: `research/stage1b_evidence_integration_v1/STAGE1B_ACQUISITION_MANIFEST.json`
  - SHA-256: `78d31aad2a3a1a9e7327bf49a7164531e0d5a5a165d5490ebf3ab43ad77b5f14`
  - Records: 767
  - Train: 480 frames / 60 sequences
  - Validation: 160 frames / 20 sequences
  - Test: 127 frames / 20 sequences — **excluded from Wave 3**
  - Sequence overlap train/validation, train/test, validation/test: 0
- The local `data/co3d` tree contains 1,145 JPEGs, while the Stage 1B manifest
  enumerates 767 records. The difference is **unresolved** and is not silently
  reconciled. A Wave 3 evaluator must use the manifest-selected records, not a
  directory count.
- Stage 1C split manifest for exclusion reference:
  `97fa805ff8682273ca4a798ff1e8bd4c3d055446f191f532cb5ae55770cf360f`.
- Camera identity/session grouping is unavailable (`camera_name` null); no
  filename-derived provenance is permitted.
- Test data must not be opened until encoder/head/calibration artifacts are
  frozen. No threshold tuning on test is permitted.

## 3. Supervision available for each head

| Head | Available target | Status |
|---|---|---|
| Objectness | Detection/box targets where CO3D annotations actually provide them | **INSUFFICIENT IN CURRENT MANIFEST** (manifest has no box records) |
| Box mean/uncertainty | CO3D box annotations where present; held-out residuals for variance | **NOT AVAILABLE IN CURRENT MANIFEST** |
| Soft mask | CO3D masks/constructed masks where valid | **NOT AVAILABLE IN CURRENT MANIFEST** |
| Category | Sequence category label | Available; 3 configured CO3D categories plus unknown/other |
| Color family | None in CO3D development records | **UNSUPPORTED / UNCALIBRATED** |
| Visibility | Controlled occlusion construction only | **SYNTHETIC ONLY** |
| Geometry variance | Held-out box residuals | **NOT AVAILABLE WITHOUT BOX TARGETS** |
| Object token | No direct label; representation only | Not a supervised head |
| Scene token | No direct label; context only | Not a supervised head |
| Existence | No calibrated detection-probability/visibility/existence model | **NOT IMPLEMENTED** |

Objectness is not an existence target. A missed detection is not `entity_present=0`
without the required detection-probability and visibility model. No camera,
tracking, reliability, dependence, or color labels are fabricated.

## 4. Metrics and acceptance thresholds

`g5-eval-v1` uses sequence-level metrics and sequence-level uncertainty. Frames
within one sequence are not independent experimental units.

| Metric | Threshold | Status |
|---|---|---|
| Detection AP50 | ≥ 0.70 | **SOURCE TARGET** (v0.4 validation table) |
| Box median IoU | 0.50 | **PROPOSED — NOT FROZEN** |
| Mask mean IoU | 0.40 | **PROPOSED — NOT FROZEN** |
| Category top-1 accuracy | 0.60 | **PROPOSED — NOT FROZEN** |
| Color top-1 accuracy | — | **UNRESOLVED — no valid labels** |
| Visibility macro-F1 | 0.50 | **PROPOSED — NOT FROZEN; synthetic-only evidence** |
| Factor ECE (15 bins) | ≤ 0.05 | **SOURCE TARGET** |
| Factor Brier score | Better than prior-only reference | **SOURCE TARGET** |
| Factor NLL | No numerical threshold | **UNRESOLVED** |
| Worst-class ECE | Report; no frozen threshold | **UNRESOLVED** |
| Reliability curve | Report all 15 bins; no frozen threshold | **INFORMATIONAL** |

The source target is **AP50 ≥ 0.70** and **ECE ≤ 0.05**, with Brier better than a
prior-only reference. The mask, box, category, and visibility numbers above are a
proposal with practical rationale, not accepted G5 thresholds. They must be
approved and frozen before test data are opened. A threshold proposal is not a
pass.

## 5. Calibration protocol

1. Fit perception heads on train sequences only.
2. Fit each calibration artifact on validation sequences only. Record head,
   method, parameters, fit split, dataset-manifest hash, checkpoint hash, ontology
   version, calibration version, and class vocabulary.
3. Freeze calibration artifact bytes and SHA-256 before test access.
4. Evaluate once on the held-out sequence split. No refitting or threshold
   adjustment after opening test.
5. Report NLL, Brier, ECE (15 bins), reliability curves, class-conditional ECE,
   and worst-class ECE per head.
6. A calibration improvement is not evidence that the underlying likelihood
   model is scientifically correct. No uncalibrated softmax is inserted as a
   likelihood.

No calibrated artifact exists for real Wave 3 data. The code returns
`UNCALIBRATED` and refuses to emit a factor until a validation-fitted artifact is
provided.

## 6. Baselines and component ablations

Required comparisons before any G5 claim:

- Prior-only categorical reference.
- Random/untrained head reference.
- Frozen DINOv2 + FPN + decoder full model.
- Remove FPN or use only layer 12.
- Remove the object-query decoder or reduce query count.
- Category-only, color-only, visibility-only factor ablations.
- Calibrated vs uncalibrated factor comparison, reported separately.
- Detection-only baseline for objectness and box localization.

All comparisons use the same sequence-disjoint split and the same preprocessing
version. A component is not credited from a point estimate without an uncertainty
interval.

## 7. Statistical uncertainty

- Sampling unit: **sequence**, not frame.
- Report 95% percentile bootstrap intervals from 1,000 sequence-level resamples.
- For paired baseline differences, use a paired sequence bootstrap and report a
  confidence interval for the difference.
- Report category and visibility-condition breakdowns.
- Do not use the Forge 1 pp estimate (≈1,300) as an automatic G5 sample-size
  requirement. It is **REPORTED / UNVERIFIED**; a Wave 3 pilot and a frozen power
  calculation are required.
- If a stratum has too few sequences, report it as underpowered rather than
  treating frames as independent.

## 8. Frozen/unfrozen status

**Frozen:** implementation identity, preprocessing, ontology, sequence unit,
calibration-fit rule, metrics, baseline list, uncertainty method, test-exclusion
rule.

**Not frozen:** dataset manifest completeness, box/mask/color supervision,
numerical factor/mask thresholds, sample size, trained checkpoints, calibration
artifacts.

**G5 status: NOT RUN.** No held-out detection or factor evaluation has been
performed. The synthetic smoke test establishes contract behavior only.
