# G5 Development-Data Expansion — Authorization Package (Preparation)

**Status:** PREPARATION ONLY · **NO DATA ACQUIRED** · **NO SPLIT CHANGED** · **NO TRAINING** ·
**AUTHORIZATIONS PENDING SIGNATURE** · **G5 NOT RUN**
**Date:** 2026-12-01
**Amendment:** ADR-016-AMD-001 (§7).
**Prepared records:** `G5_DEV_DATA_EXPANSION_AUTHORIZATION_RECORDS.json`.

---

## 1. Purpose and boundaries

This package prepares the proposed ~800-frame development training expansion so that, once the
required authorizations are recorded, acquisition can proceed without leakage or scope drift. It
does **not** acquire data, change the development split, or train anything. D-10 remains in
force: no holdout data may be used for training, calibration, model selection or tuning.

## 2. Eligible population

Source population: amended audit clean set (audit root `c017785f…`), 289 sequences, 1,836 frames,
10 categories:

| Category | Clean sequences | Frames |
|---|---:|---:|
| apple | 28 | — |
| banana | 35 | — |
| bottle | 30 | — |
| bowl | 7 | — |
| cake | 35 | — |
| cup | 38 | — |
| donut | 14 | — |
| orange | 33 | — |
| sandwich | 29 | — |
| vase | 40 | — |
| **Total** | **289** | **1,836** |

Eligibility filters (all must hold):

1. Sequence not in the exposed Stage 1B/1C test partition (30 sequences, 185 frames) and not in
   the quarantine/exposure list.
2. Sequence not in the confirmatory holdout reserve or any reserved candidate set.
3. Sequence has a valid content hash and manifest entry (S-11 frame identity).
4. Category has a train-partition prototype available, or will acquire one under this expansion.
5. No near-duplicate conflict flagged by the H-2 audit (single-valued frames recorded as
   non-evidential but retained).

The ~1,007 dev-available sequences (per prior audit) are the upper bound; the expansion selects
from this pool only.

## 3. Proposed expansion: 10 sequences × 8 frames per category

| Item | Value |
|---|---|
| Categories | 10 (all retained; no category dropped) |
| Sequences per category | 10 |
| Frames per sequence | 8 (protocol-listed frames; ≥ 3 frames per sequence eligibility floor) |
| Approx. train frames | ~800 |
| Sampling | Deterministic by content hash order, sequence-disjoint, stratified by category |
| Partition | Train only |
| Excluded from expansion | Exposed test sequences, holdout reserve, many-view `set_lists_manyview_test_0` (OD-D14-3) |

Per-category distribution is balanced by construction (10 sequences each) to support the
S-02 category-balanced estimand and the per-category n floors (≥ 8 preferred, ≥ 10 ideal).

## 4. Bounding-box supervision and provenance

1. Masks (where available) are converted to tight bounding boxes; the mask→box derivation is
   recorded as **derived** supervision, not native box labels.
2. Each frame record carries: `sequence_id`, `frame_id`, `category`, `box` (x1,y1,x2,y2),
   `partition`, `mask_path` (if any), `mask_sha256`, `frame_sha256`, `source_archive`,
   `annotation_provenance`, `derived_from_mask` flag.
3. Frames without masks are not admitted for box supervision; category-only sequence labels are
   not permitted (D-11, mask-link justification preserved).
4. Annotation provenance records the annotator/source, date and method; no synthetic labels.

## 5. Storage and annotation plan

| Item | Value |
|---|---|
| Mask storage (current estimate) | ~2.1 GiB |
| Recommended budget | 6.0 GiB (R-STORAGE) |
| Annotation format | JSON manifest with content hashes (S-11 frame manifest) |
| Storage location | Approved local storage only; no redistribution |
| Retention | Versioned manifest + hash; original artifacts preserved |

## 6. Leakage prevention

1. **Sequence-disjoint split:** train/validation/test partitions share no sequence. The expansion
   adds sequences to the train partition only; validation and test partitions are not modified.
2. **No holdout touch:** confirmatory holdout images, masks, labels and outcomes are never
   consulted for selection, sampling or annotation. D-10 in force.
3. **No pilot reuse:** expansion sequences are not reused as confirmatory sequences; pilot
   sequences (development only) are never reused as confirmatory.
4. **Deterministic selection:** selection order is by content hash, recorded and reproducible;
   no post-hoc selection after seeing outcomes.
5. **Manifest hash:** the expanded frame manifest's SHA-256 is recorded in the preregistration
   before any evaluation.
6. **Near-duplicate audit:** expanded sequences pass the same H-2 near-duplicate audit before
   admission; single-valued frames recorded as non-evidential.

## 7. Train / calibration / pilot separation

| Partition | Use | Constraints |
|---|---|---|
| Train | Head and comparator training; prototype construction | Masks/boxes only; no holdout |
| Validation | Calibration fitting (validation-only); development benchmark | No training; no selection |
| Pilot (development only) | Variance/effect-size estimation for sample size | Exploratory; labelled; never holdout; no model selection |
| Test (exposed Stage 1B/1C) | Descriptive/exploratory only | Not a fresh holdout |
| Confirmatory holdout | G5 evaluation, once | Sealed; one-shot; never for training/calibration/selection/tuning |

## 8. Mask-box-v1 compatibility

The expanded supervision must remain compatible with the existing mask-derived box pipeline:

- Box derivation: tight box from mask (min/max of mask pixels), with a documented padding rule
  if any (recorded, not invented post-hoc).
- Category assignment: sequence-level category label treated as object-level label only where a
  valid mask/box identifies the single object (D-11 preserved).
- Ontology and preprocessing unchanged (`preprocess-v1-518-rgb-imagenet`).
- No change to thresholds, metrics or acceptance rules.

## 9. Expected readiness improvement

Current dev state: 76 train frames, 160 validation frames, 59 sequences, 10 categories. The
64-query head is not defensibly trainable on 76 frames.

After expansion (~800 train frames, balanced 10 seq/cat):

- Train frames increase ~10×, supporting defensible training of the RHAN head and the comparator.
- Category balance improves per-category variance estimates for the S-02 estimand.
- Prototype coverage: all 10 categories retain train-partition prototypes (currently all have
  one; expansion hardens this).
- Training-readiness gate can be re-run with adequate frame counts; readiness improves from
  "DRY_RUN_READY_NOT_TRAINED" toward "TRAINABLE" **only after** authorization and acquisition.
- No claim of trained-model performance is made; readiness is a precondition, not evidence.

## 10. D-10 scope assessment

D-10 (confirmatory holdout) remains **in force within its existing scope**. The expansion:

- Does **not** alter the holdout population, reservation or sealing.
- Does **not** use any holdout image, mask, label or outcome.
- Does **not** change D-10's source options or the OD-D14 decisions.
- Is confined to the **development training split**.

D-10 scope is unchanged; only its precondition (adequate dev supervision) is being prepared.

## 11. Authorization records (prepared, pending signature)

See `G5_DEV_DATA_EXPANSION_AUTHORIZATION_RECORDS.json`. Prepared (not granted):

| Request | Category | Subject | Status |
|---|---|---|---|
| R-01 | data_use | co3d-v2-development-expansion | prepared_pending_signature |
| R-02 | annotation_acquisition | mask-and-box-supervision-expansion | prepared_pending_signature |
| R-STORAGE | storage | expanded-mask-storage | prepared_pending_signature |
| R-LICENSING | dataset_licensing | co3d-v2-license-confirmation | prepared_pending_signature |

Transcription into `G5_AUTHORIZATION_REGISTRY.json` occurs only after signature with approver
identity, role, date and instrument. No acquisition until then.

## 12. Provenance

- `G5_TRAINING_READINESS.json` (76 train / 160 validation frames, 504,837 params, dry-run ready).
- `G5_DECISION_PACKAGE_2026-12-01.md` §3 (dev-data expansion plan).
- Amended audit clean counts (apple 28, banana 35, bottle 30, bowl 7, cake 35, cup 38, donut 14,
  orange 33, sandwich 29, vase 40).
- `G5_EXTERNAL_AUTHORIZATION_AUDIT.md` (R-01…R-04 request texts).
- No commit. No data acquired. No split changed. No training. No holdout access.