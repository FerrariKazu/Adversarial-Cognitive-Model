# G5 Comparator Specification — Option B (Co-Primary)

**Status:** SPECIFICATION · **OWNER-APPROVED ARRANGEMENT (2026-12-01)** · **NOT YET FROZEN** ·
**NO TRAINING** · **NO DATA ACQUIRED** · **G5 NOT RUN**
**Date:** 2026-12-01
**Governs:** `ADR_016_AMENDMENT_001_COMPARATOR_CO_PRIMARY.md` §2–§6, S-05, S-08, S-09, S-11.
**Amendment:** ADR-016-AMD-001.

---

## 1. Purpose and scope

This specification defines the two co-primary comparators for the G5 compound acceptance criterion
and the conditions under which they are frozen and evaluated. It does not train, select or acquire
anything. It binds implementation, configuration, checkpoint and derived-artifact provenance by
content hash **when available**; final hashes are bound once the development dataset and training
population are authorized and frozen.

## 2. Shared output contract (both comparators)

Both comparators must satisfy the S-05 output contract and be evaluated on the identical population:

| Field | Requirement |
|---|---|
| Candidates per frame | Exactly 64 |
| Fields | box (x1,y1,x2,y2), score in (0,1], category, sequence_id, frame_id, candidate_id |
| Threshold / NMS | None before evaluation |
| AP integration | All-point (S-01) |
| Matching | IoU ≥ 0.50, one-to-one, same category (D-0a) |
| Population | Identical sealed/development population and per-sequence pairing (S-08) |
| Frame identity | Non-null `(sequence_id, frame_id)`; manifest-backed (S-11) |

A comparator that cannot meet the contract is a design blocker to be resolved before training, not
a reason to filter the candidate's output.

## 3. Co-primary A — prior-only detector

| Element | Specification |
|---|---|
| Algorithm id | `rhan-prior-only-detector/v1` |
| Implementation | `rhan_atlas/evaluation/prior_only.py` |
| Implementation hash | `594efbd2…c2a0ec` (full hash in preregistration) |
| Image dependence | None — no image is read |
| Box | Fixed 8×8 tile grid (marginal location/scale) |
| Score | Constant `1 − slot/128` |
| Category | Manifest's authoritative sequence assignment |
| Training | None |
| Calibration | None (reference) |
| Candidates | 64 per frame, canonical slot order, deterministic, identical for every frame of a sequence |
| Preprocessing | None |
| Provenance | Deterministic algorithm specification; no checkpoint |

Status: ADR-designated primary reference; retained as co-primary A. Unchanged by this amendment.

## 4. Co-primary B — DINOv2 prototype flexible detector

### 4.1 Backbone

| Element | Specification |
|---|---|
| Model | DINOv2 ViT-B/14 |
| Checkpoint SHA-256 | `0b8b82f8…8c73` (full hash in preregistration) |
| Training of backbone | None — frozen |
| Input preprocessing | `preprocess-v1-518-rgb-imagenet` |

### 4.2 Feature extraction

1. Decode frame to RGB, apply preprocessing `preprocess-v1-518-rgb-imagenet`.
2. Forward through frozen DINOv2 ViT-B/14; extract patch tokens.
3. Unit-normalize patch tokens (L2 norm).
4. Record feature tensor shape, dtype and content hash per frame.

### 4.3 Prototype construction (training data only)

1. For each training-partition frame with a valid ground-truth box and feature tensor:
   - Compute the tile grid mask covering the GT box.
   - Take the mean of unit-normalized patch tokens whose centres fall in the mask.
   - L2-normalize the resulting vector.
2. Accumulate per category: sum of unit vectors and count of contributing frames.
3. Divide sum by count; L2-normalize. This is the category prototype.
4. A category with zero contributing training frames has no prototype and is excluded from the
   population (as in the development benchmark); this is recorded, not silently skipped.

**Leakage control:** prototypes are derived from the **train partition only**. No validation,
pilot, holdout or test frame contributes to any prototype. The train/validation split is frozen
before prototype construction.

### 4.4 Flexible proposal generation

1. Generate a dense grid: 12×12 positions × 3 scales.
2. For each candidate box, compute the mean unit tile feature inside the box.
3. Score = cosine similarity between that mean feature and the category prototype.
4. Apply greedy NMS to retain exactly 64 proposals per frame.
5. Canonical slot ordering after NMS (deterministic).
6. Output exactly 64 candidates per frame with scores in (0, 1].

### 4.5 Training and calibration

- No training. No gradient updates. No hyperparameter tuning.
- No calibration fitting on validation or holdout outcomes.
- No selection among model variants using pilot or holdout outcomes.
- The comparator is training-free by construction; this is auditable from the code path.

### 4.6 Provenance requirements (to verify / bind)

| Item | Requirement | Current status |
|---|---|---|
| Exact feature-extraction procedure | Frozen backbone, patch-token extraction, unit normalization | to verify |
| Prototype construction from training data only | Train partition only; documented split | to verify |
| Flexible proposal generation | 12×12 × 3 scales, greedy NMS to 64 | to verify |
| Fixed proposal count of 64 | Contract-checked per frame (S-05) | to verify |
| No calibration / tuning / selection using outcomes | Training-free code path | to verify |
| Complete configuration, source, checkpoint, artifact provenance | Config hash, source hash, backbone hash, prototype artifact hash | to bind when authorized |

**Binding schedule:** final comparator artifact hashes are bound in the preregistration once the
development dataset and training population are authorized and frozen. Until then the
implementation is specified but not frozen.

## 5. Freezing procedure

Before any test access, the preregistration must record for each co-primary comparator:

1. Algorithm / implementation id and code hash.
2. Checkpoint hash (prior-only: deterministic algorithm spec; DINOv2 prototype: backbone
   checkpoint hash).
3. Exact outputs (box, score, category, sequence/frame identity, candidate_id).
4. Preprocessing version.
5. Matching procedure (IoU 0.50, one-to-one, same category).
6. Evaluation configuration (no threshold, no NMS, all 64 candidates, all-point AP).
7. Derived artifact hashes (prototype vectors) for the DINOv2 prototype arm.
8. Shared-backbone limitation statement.

No refitting, threshold adjustment or margin change after opening test.

## 6. Shared-backbone limitation

If the RHAN candidate also uses DINOv2 ViT-B/14, the two arms share encoder weights. This
weakens the independence of the comparison (shared failure modes in the encoder affect both
arms). This specification requires the limitation to be recorded in the preregistration and in
the final report. Mitigations (independent encoder for the prototype, or a classical proposal
generator) require a new owner decision and are not adopted here. The same caveat applies to the
patch-energy diagnostic if reported.

## 7. Reporting

1. Each co-primary comparison is a separate paired sequence-level analysis on the identical
   population and pairing.
2. Each reports its own Δ, 95% percentile bootstrap CI (1,000 resamples, fixed seed), and LCB95,
   under the S-02 category-balanced estimand.
3. The report states the compound rule and the pass/fail outcome for each comparator and for the
   compound.
4. The report discloses the shared-backbone limitation and the training-free nature of the
   prototype.
5. Δ₁ and Δ₂ are not pooled, averaged or combined.
6. Patch-energy and other diagnostics are reported separately and never substitute for gate
   statistics.
7. The IUT interpretation and joint-power evidence (or its absence) are reported.

## 8. Provenance

- `ADR_016_AMENDMENT_001_COMPARATOR_CO_PRIMARY.md`.
- `G5_COMPARATOR_AUDIT.md`, `G5_COMPARATOR_DEV_BENCHMARK.md` and `.json`.
- `rhan_atlas/evaluation/prior_only.py`, `rhan_atlas/evaluation/image_conditioned_prior.py`.
- No commit. No training, calibration, seal or opening.