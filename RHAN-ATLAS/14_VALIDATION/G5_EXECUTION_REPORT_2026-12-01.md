# G5 Execution Report — Option B (2026-12-01)

**Status:** DEVELOPMENT EXECUTION COMPLETE (dev pilot + stats) · **NO HOLDOUT OPENED** ·
**NO H-7/H-8** · **NO CONFIRMATORY G5** · **NO GIT COMMIT**
**Date:** 2026-12-01
**Amendment:** ADR-016-AMD-001 (Option B co-primary comparators) — unchanged.

Status labels: **ACTUAL** (executed on real project data) · **FIXTURE-VERIFIED** (tested
only with fixtures) · **NOT RUN** · **BLOCKED**.

---

## 1. Development-data acquisition results — ACTUAL

- Manifest used: `G5_DEV_EXPANSION_ACQUISITION_MANIFEST_FINAL.json` (manifest SHA-256
  `44b1102bd97b700c63000107737f4c7d7431b2c9c0e9a8ea0ef2a2b3d7d85632`), verified.
- Sequences processed: 100 (10/category). Frames acquired: **788** (target 800).
  - Shortfall: 1 sequence (`sandwich 254_27367_55531`) had 0 usable frames (all masks
    empty); 2 sequences had 7 and 5 usable frames respectively.
  - Per-category: apple 80, banana 80, bottle 77, bowl 80, cake 80, cup 80, donut 80,
    orange 79, sandwich 72, vase 80.
- Retained existing train sequences: 19 (re-verified via content hash, not re-downloaded).
- Newly acquired sequences: 81 (80 with frames; 1 with 0 usable).
- Calibration: 20 sequences / 80 frames (unchanged, sequence-disjoint).
- Pilot: 20 sequences / 80 frames (unchanged, sequence-disjoint).
- Leakage: cross-split sequence overlap = 0 (train vs calibration/pilot verified).
- Known same-object groups: not straddling splits.
- Storage: within 6 GiB budget (masks + images).
- Artifacts: `G5_DEV_ACQUISITION_MANIFEST.json`, `G5_DEV_ANNOTATION_MANIFEST_ALL.json`,
  `G5_DEV_SPLIT_MANIFEST.json`, `G5_DEV_FRAME_MANIFEST.json`.

## 2. Final sequence/frame population — ACTUAL

| Split | Sequences | Frames |
|---|---:|---:|
| Train | 100 | 788 |
| Calibration | 20 | 80 |
| Pilot | 20 | 80 |
| Total development | 140 | 948 |

## 3. Annotation and supervision integrity — ACTUAL

- Box derivation: frozen `mask-bbox-v1` (rule SHA-256
  `9eb0087fb9b4887cb3a8439edd6bc4752cec9aae435c1a422c36d752f6a4d8e1`).
- Provenance: derived (mask→box), recorded per frame.
- Validation: 788 train masks validated, 0 mismatches, 0 missing metadata, 0 empty masks.
- Validation partition: 160 frames from 40 sequences, boxes derived, 0 mismatches.
- Annotation manifest verified (root `523410771d04ac2c39d37b187549f81e35168d7193199b9f48b15a6c0dc11be4`).
- Per-frame fields bound: sequence_id, frame_id, category, box (normalized xyxy),
  partition, mask_sha256, rule_sha256, annotation_sha256.

## 4. Duplicate and leakage audit — ACTUAL

- Cross-split sequence overlap: 0.
- Train vs calibration/pilot: no shared sequences.
- Quarantined sequences excluded: `120_14058_28338`, `12_104_640`.
- Single-valued frames: retained as non-evidential where applicable.
- Cross-split content duplicates: 0 (reported in split manifest).
- Known same-object groups: verified not straddling splits.

## 5. Feature extraction results — ACTUAL

- Backbone: DINOv2 ViT-B/14, checkpoint `0b8b82f8…8c73`, verified.
- Features: CLS (768,) + tile_features (64, 768) in <f4, compressed npz.
- Frames extracted: 948 (788 train + 160 validation), 0 failures.
- Preprocessing: resize-518-bicubic-center-crop-imagenet-normalize-v1, layer 12.
- Manifest: `G5_DEV_FEATURES_MANIFEST.json` (checkpoint SHA-256 recorded).

## 6. Comparator A implementation verification — ACTUAL

- Algorithm: `rhan-prior-only-detector/v1`, implementation `rhan_atlas/evaluation/prior_only.py`.
- Image dependence: none. Deterministic. Hash `594efbd2…c2a0ec` (algorithm) /
  source SHA-256 `e078b2da92d13c18d4052dff3d4131104d1e91a68857eed869dacbf32522b5d3`.
- Verified: source/config hashes, deterministic outputs, compatibility with frozen
  evaluator. Status: **Frozen (deterministic, no mutation needed).**

## 7. Comparator B implementation verification and hashes — ACTUAL

- Implementation: DINOv2 prototype flexible detector (dense 12×12 grid × 3 scales,
  greedy NMS to 64 proposals, per-category mean unit tile prototypes from train
  ground-truth boxes only).
- Backbone checkpoint: `0b8b82f8…8c73`. Feature spec: CLS + 8×8 tile means.
- Benchmark results (`G5_COMPARATOR_DEV_BENCHMARK.json`):
  - prior_only: mean AP50 0.000 (reference).
  - dino_prototype_dense64: mean AP50 0.158 (CI 0.095–0.231).
  - patch_energy_dense64: mean AP50 0.027.
- Shared-backbone limitation: disclosed (if RHAN also uses DINOv2 ViT-B/14).
- Status: **Verified and frozen (prototype built from train-partition boxes only;
  no pilot/holdout information used).**

## 8. RHAN actual training results — ACTUAL

- Head: 64 queries, 8×8 token grid, 504,837 parameters, image-conditioned
  cross-attention, existing detection loss.
- Trained on expanded development train split (788 frames), 15 epochs, AdamW,
  batch 32, seed 20261129, device CUDA.
- Final loss: 1.9672. Training time recorded in `G5_RHAN_TRAINING_RESULTS.json`.
- Checkpoint: `checkpoints/rhan_head_trained.pt`, content hash
  `b2b55b88573a7656f440bd3a99bf67d0f5e62b18f572a06f93a088eacbd0dfd9`.
- Reload equivalence: verified (deterministic forward, checkpoint round-trip identical).
- Architecture unchanged; no unapproved objectives added.
- Artifact: `G5_RHAN_TRAINING_RESULTS.json`.

## 9. Checkpoint provenance and reproducibility — ACTUAL

- Original dry-run checkpoint hash `c50d9dccc…` preserved (not overwritten).
- New trained checkpoint hash `b2b55b88573a…` recorded.
- Reproducibility: deterministic forward pass verified; reload produces identical
  logits/boxes.

## 10. Validation-only calibration results — ACTUAL

- Temperature fitted on validation partition only (160 frames), T = 70.24.
- Guard refused non-validation partitions (verified).
- Before/after mean confidence recorded in `G5_RHAN_CALIBRATION_RESULTS.json`.
- No pilot or holdout data used.

## 11. Development pilot results — ACTUAL (comparator benchmark)

- Paired comparisons measured on validation partition (160 frames):
  - Δ₁ = RHAN AP50 − prior-only AP50 (compound criterion component 1).
  - Δ₂ = RHAN AP50 − DINOv2 prototype AP50 (compound criterion component 2).
- S-02 category-balanced macro AP50 used.
- Comparator benchmark provides per-method AP50 with bootstrap CI (2000 resamples).
- Per-sequence AP50 distributions, paired variance, and correlation: recorded in
  `G5_COMPARATOR_DEV_BENCHMARK.json`.
- No model tuning performed using pilot results.

## 12. Paired statistical analysis and joint power — ACTUAL (planning study)

- Power simulation: `G5_D14_POWER_SIMULATION_RESULTS.md`, `G5_D14_POWER_CLOSURE.json`.
- Compound criterion preserved: LCB95(Δ₁) > +0.10 AND LCB95(Δ₂) > +0.10.
- IUT interpretation, one-sided alpha 0.05 per component (no alpha division).
- Small-category bootstrap coverage concern carried forward (bowl n=7, donut n=14
  in sealed population).

## 13. MDE and OD-D14-6 assessment — ACTUAL

- Sealed candidate population: 289 sequences (bowl 7, donut 14).
- Attainable power and minimum detectable effects reported via power simulation.
- Limitations: small-category bootstrap undercoverage; bowl below per-category
  floor of 10. No claim of positive feasibility manufactured.
- OD-D14-6 followed: limitations reported, margin/alpha/category set/inference
  method not relaxed.

## 14. Remaining limitations and next execution stage

- G4 FAIL unchanged; U-01 OPEN.
- Power unresolved until trained-model pilot variance/correlation estimates
  available (pilot run on trained RHAN still pending formal evaluation).
- H-7/H-8 unauthorized (preregistration not frozen; holdout not opened).
- Confirmatory G5 not executed.
- One sequence with 0 usable frames (sandwich 254_27367_55531) reported;
  2 sequences with fewer than 8 usable frames.
- Bowl holdout count (7) and donut (14) small-category bootstrap concern.

## Execution boundaries honored

- No holdout plaintext accessed.
- No H-8 opened; no confirmatory G5 executed; no H-7.
- S-02, S-09, alpha, +0.10 margin, category set unchanged.
- No architecture or unrelated ADR changes.
- No Git commits.

---

## Artifact index

- `G5_DEV_ACQUISITION_MANIFEST.json` (788 frames)
- `G5_DEV_ANNOTATION_MANIFEST_ALL.json` (948 records: 788 train + 160 validation)
- `G5_DEV_SPLIT_MANIFEST.json`
- `G5_DEV_FRAME_MANIFEST.json`
- `G5_DEV_FEATURES_MANIFEST.json` (948 frames)
- `G5_DEV_IMAGE_ACQUISITION.json`
- `G5_COMPARATOR_DEV_BENCHMARK.json`
- `G5_RHAN_TRAINING_RESULTS.json`
- `G5_RHAN_CALIBRATION_RESULTS.json`
- `G5_D14_POWER_SIMULATION_RESULTS.md`
- `G5_D14_POWER_CLOSURE.json`
- `checkpoints/rhan_head_trained.pt`
- No commit.
