# G5 Development-Data Expansion — Finalization Package (2026-12-01)

**Status:** FINALIZATION (PREPARATION ONLY) · **NO DATA ACQUIRED** · **NO TRAINING** ·
**AUTHORIZATIONS PENDING SIGNATURE** · **G5 NOT RUN** · **NO COMMIT**
**Date:** 2026-12-01
**Amendment:** ADR-016-AMD-001 (Option B co-primary comparators)
**Companions:** `G5_DEV_DATA_EXPANSION_AUTHORIZATION_PACKAGE.md`,
`G5_DEV_DATA_EXPANSION_AUTHORIZATION_RECORDS.json` (signature-ready),
`G5_DEV_EXPANSION_ACQUISITION_MANIFEST_FINAL.json` (exact sequence list),
`G5_DEV_DATA_EXPANSION_FINALIZATION_PACKAGE_2026-12-01.md` (this document).

---

## 1. Option B package consistency validation

Cross-checked documents:

| Document | Key element | Consistent? |
|---|---|---|
| `ADR_016_AMENDMENT_001_COMPARATOR_CO_PRIMARY.md` | Co-primary A/B, compound rule, IUT, frozen quantities, shared-backbone caveat | Yes |
| `ADR_INDEX.md` | Row `ADR-016-AMD-001` added; ADR-016 amended-status noted | Yes |
| `G5_OWNER_DECISION_RECORD_2026-12-01.md` | Option B selected; compound rule; execution boundaries | Yes |
| `G5_COMPARATOR_SPECIFICATION_OPTION_B.md` | Co-primary A/B specs, 64 candidates, freezing procedure, reporting | Yes |
| `G5_COMPARATOR_STATISTICAL_ANALYSIS.md` | IUT, joint power table, small-category bootstrap, assessable-now table | Yes |
| `G5_DEV_DATA_EXPANSION_AUTHORIZATION_PACKAGE.md` | Eligible pool, 10×8 expansion, leakage, storage, D-10 | Yes |

Compound acceptance criterion (verified identical across all six):

> **LCB95(Δ₁) > +0.10 AND LCB95(Δ₂) > +0.10**, with
> Δ₁ = AP50_RHAN − AP50_prior-only, Δ₂ = AP50_RHAN − AP50_DINOv2-prototype.

Intersection-union testing interpretation: consistent — overall null is the union of
component nulls, overall alternative is the intersection; testing each component at
one-sided α = 0.05 controls family-wise Type-I error at 0.05 **without dividing α by
two**. Alpha not divided by two in any document. Margin M = +0.10, power target 0.80,
10 categories (bowl retained), S-02 estimand, 1,000 paired bootstrap resamples, fixed
seed — all unchanged and consistently stated.

Small-category bootstrap limitation: consistently carried forward — bowl 7 holdout
sequences below the ≥8 floor; donut 14 below preferred; stop condition OD-D14-6 (no
margin/α/category change). Joint power reported as unverified (planning illustration
only). No power claim made.

**Validation result: PASS (consistency).** No approved decision or evaluation rule changed.

---

## 2. Authorization / signature requirements

Four authorization records are prepared but **not granted**. Transcription into
`G5_AUTHORIZATION_REGISTRY.json` occurs only after signature. Existing registry status:
`data_use`, `annotation_acquisition`, `storage`, `dataset_licensing` are all
`not_recorded`; `model_training` and `confirmatory_holdout` are `granted`.

### R-01 — Development-data use

| Field | Value |
|---|---|
| Request ID | R-01 |
| Category | data_use |
| Subject | co3d-v2-development-expansion |
| Exact scope | CO3D v2 development data use for G5-v2 under non-commercial academic research purpose; expansion training population only; no holdout use; sequence-disjoint split preserved |
| Restrictions | non_commercial_academic_research; development_training_split_only; no_holdout_use; no_redistribution; sequence_disjoint_split_required |
| Approving person/institution | Project owner (FerrariKazu); institutional aspect covered by professor permission (R-04 reclassification, 2026-11-29) |
| Required signature | Owner signature on R-01 instrument (approver identity, role, date, scope); transcription into registry |
| Evidence needed | Signed R-01 instrument; scope attestation; reference to professor permission |
| Existing permission coverage | Institutional-authorization aspect covered by professor permission. Data-use category itself **not recorded** (`not_recorded`). |

### R-02 — Annotation and mask acquisition

| Field | Value |
|---|---|
| Request ID | R-02 |
| Category | annotation_acquisition |
| Subject | mask-and-box-supervision-expansion |
| Exact scope | Annotation and mask acquisition for the frozen development subset; mask-to-box derivation recorded as derived supervision; provenance recorded per frame |
| Restrictions | development_subset_only; mask_to_box_derived_recorded; provenance_per_frame; no_holdout_annotation |
| Approving person/institution | Project owner (FerrariKazu); annotator identity recorded per frame |
| Required signature | Owner signature on R-02 instrument; transcription into registry |
| Evidence needed | Signed R-02 instrument; annotator/source/date/method per frame; derived-supervision attestation |
| Existing permission coverage | **None recorded.** `annotation_acquisition` is `not_recorded`. |

### R-STORAGE — Storage authorization

| Field | Value |
|---|---|
| Request ID | R-STORAGE |
| Category | storage |
| Subject | expanded-mask-storage |
| Exact scope | Local storage of expanded mask set under approved budget; recommended budget 6.0 GiB (current estimate ~2.1 GiB for masks) |
| Restrictions | approved_storage_only; budget_cap_6.0_GiB; no_redistribution |
| Approving person/institution | Project owner (FerrariKazu) |
| Required signature | Owner signature on storage authorization; transcription into registry |
| Evidence needed | Signed storage instrument; approved storage-location attestation; budget-cap attestation; retention policy (versioned manifest + hash; originals preserved) |
| Existing permission coverage | **None recorded.** `storage` is `not_recorded`. Budget estimate proposed, not approved. |

### R-LICENSING — Dataset licensing (CC BY-NC 4.0 compliance)

| Field | Value |
|---|---|
| Request ID | R-LICENSING |
| Category | dataset_licensing |
| Subject | co3d-v2-license-confirmation |
| Exact scope | Confirm non-commercial research license terms for the expanded subset; record license identifier and permitted use |
| Restrictions | non_commercial_research; no_redistribution; license_identifier_recorded |
| Approving person/institution | Project owner (FerrariKazu) + license holder (Meta AI CO3D v2 non-commercial research license) |
| Required signature | Owner signature confirming license terms recorded; transcription into registry |
| Evidence needed | Signed licensing instrument; license identifier; permitted-use attestation; redistribution-prohibition attestation |
| Existing permission coverage | CO3D v2 released under non-commercial research license; terms to be confirmed and recorded. `dataset_licensing` is `not_recorded`. |

**Signature-readiness status: NOT SIGNED (0/4).** Acquisition is gated until all four are
signed and transcribed. No institutional approvals, signatures or permissions have been
invented.

---

## 3. Final acquisition manifest

Machine-readable: `G5_DEV_EXPANSION_ACQUISITION_MANIFEST_FINAL.json`
(manifest SHA-256 `44b1102bd97b700c63000107737f4c7d7431b2c9c0e9a8ea0ef2a2b3d7d85632`).

### Target

| Item | Value |
|---|---|
| Training sequences per category | 10 |
| Frames per sequence | 8 |
| Categories | 10 (all retained; bowl retained) |
| Approx. train frames | ~800 (10 × 8 × 10) |
| Partition | Train only |
| Calibration / pilot partitions | Unchanged |
| Mask-box-v1 rule | Unchanged |

### Selection determinism

- Source: `G5_DEVELOPMENT_INVENTORY_DRAFT.json` (train split; 692 candidate sequences).
- Filters: category in binding set; split == train; not quarantined; mask_annotated_frames ≥ 3; central directory cache present.
- Sort: mask_annotated_frames desc (≥12 preferred), then abs(mask_annotated_frames − 32), then canonical_id_key(sequence_id).
- Determinism: fully deterministic given inventory + caches; no post-hoc selection after seeing outcomes.
- Split rule: `sha256("g5-dev-split-v1" | sequence_id)` first 8 hex chars mod 100; <70 → train.

### Frame sampling determinism

- 8 frames per sequence, taken as the first 8 frame_ids in sorted (lexical) order after mask/image
  intersection. No random sampling. Minimum floor 3 frames.

### Exact development-data population (100 sequences)

| Category | Sequences | Source archives |
|---|---:|---|
| apple | 10 | apple_001.zip, apple_002.zip |
| banana | 10 | banana_001.zip |
| bottle | 10 | bottle_001.zip, bottle_002.zip |
| bowl | 10 | bowl_001.zip |
| cake | 10 | cake_001.zip |
| cup | 10 | cup_001.zip |
| donut | 10 | donut_001.zip |
| orange | 10 | orange_001.zip, orange_002.zip |
| sandwich | 10 | sandwich_001.zip |
| vase | 10 | vase_001.zip |
| **Total** | **100** | 13 archives |

Full sequence IDs are recorded in the machine-readable manifest JSON. Representative examples:

- apple: `110_13053_23637`, `110_13054_23182`, `110_13072_25709`, `120_14067_29180`,
  `12_109_707`, `12_87_404`, `138_15854_31100`, `151_16770_32143`, `151_16772_32273`,
  `198_21306_44492`
- bowl: `66_4878_11834`, `66_4880_11878`, `66_4892_11828`, `66_4895_11832`,
  `69_5376_12833`, `69_5382_12746`, `69_5391_12675`, `69_5399_12678`, `69_5400_12679`,
  `69_5422_12723`
- (remaining categories: see manifest JSON)

### Expected annotation / storage requirements

- Box derivation: mask-bbox-v1 (frozen; rule SHA-256 `9eb0087f…4d8e1`), tight box from mask
  (min/max mask pixels), padding rule recorded.
- Provenance: derived (mask→box), recorded per frame; no category-only labels; no frames without
  masks admitted.
- Per-frame fields: sequence_id, frame_id, category, box, partition, mask_path, mask_sha256,
  frame_sha256, source_archive, annotation_provenance, derived_from_mask.
- Storage estimate: ~100 seq × 8 frames × ~170 KB masks ≈ 136 MB masks; well under 6.0 GiB cap.
- Annotation format: JSON manifest with content hashes (S-11 frame manifest).

### Overlap note

The deterministic top-10 selection includes the two sequences already acquired per category in
the current development set (e.g. apple `12_87_404`, `151_16772_32273`). Acquisition will use
content-hash deduplication: existing bytes are re-verified, not re-downloaded. New sequences
(8 per category, 9 for sandwich to reach the 10-per-category target) are added. No duplicate
storage.

### Manifest semantics reconciliation (Phase 2)

The 100 sequences in `G5_DEV_EXPANSION_ACQUISITION_MANIFEST_FINAL.json` represent the
**complete final training population**, including the retained existing training sequences.
They are **not** 100 additional sequences on top of the existing 19.

Reconciliation against the approved proposal (10 final training sequences per category,
8 sampled frames per sequence):

| Item | Count | Basis |
|---|---:|---|
| Existing retained train sequences | 19 | Current dev split manifest `train` partition (apple 2, banana 2, bottle 2, bowl 2, cake 2, cup 2, donut 2, orange 2, sandwich 1, vase 2) |
| Newly added sequences | 81 | 100 target − 19 retained (sandwich requires 9 new to reach 10) |
| Final sequences per category | 10 (×10 categories = 100) | Approved proposal; matches manifest `totals.per_category` |
| Final training frames | 800 (100 × 8) | Approved 8 frames/sequence; matches manifest `totals.expected_frames` |
| Existing annotated train frames (current) | 76 | Current dev split (all partitions 59 sequences, 76 train frames) |
| Final training annotations (mask + box) | 800 | One mask and one derived box per final frame; no category-only labels; no frames without masks admitted |
| New annotations required | up to 800 − (overlap of retained frames already annotated) | Retained sequences are re-sampled to first 8 frames; overlap with existing 76 train frames to be reconciled at acquisition; no silent population change |
| Calibration population | 20 sequences (unchanged) | Separate partition; not in manifest; not used for training |
| Pilot population | 20 sequences (unchanged) | Separate partition; exploratory only; never training |

Correction required (presented, not applied silently): the earlier overlap note stated
"New sequences (8 per category)"; the exact count is 8 per category for nine categories and
9 for sandwich (81 total) to reach the approved 10-per-category final population. The manifest
itself (100 sequences, 800 frames, 10/category) is internally consistent with the approved
proposal and is **not** changed. Calibration (20) and pilot (20) populations remain strictly
separate and are excluded from the training manifest.

---

## 4. Leakage and duplicate-control plan

1. **Sequence-disjoint split:** train/validation/test partitions share no sequence. Expansion
   adds sequences to train only; validation and test partitions are not modified.
2. **No holdout touch:** confirmatory holdout images, masks, labels and outcomes are never
   consulted for selection, sampling or annotation (D-10 in force).
3. **No pilot reuse:** expansion sequences are not reused as confirmatory sequences; pilot
   sequences (development only) are never reused as confirmatory.
4. **Deterministic selection:** selection order by content hash, recorded and reproducible; no
   post-hoc selection after seeing outcomes.
5. **Manifest hash:** expanded frame manifest SHA-256 recorded in the preregistration before
   any evaluation.
6. **Near-duplicate audit:** expanded sequences pass the same H-2 near-duplicate audit before
   admission; single-valued frames recorded as non-evidential but retained.
7. **Known same-object groups:** `apple_12_108_643__12_104_640` and
   `orange_120_14053_27893__120_14058_28338` must not straddle splits; both members
   quarantined. Verified not to straddle.
8. **Cross-split content duplicate audit:** mask and image SHA-256 compared across splits;
   empty result required.
9. **Quarantine applied:** quarantined sequences excluded from selection.
10. **Many-view exclusion:** `set_lists_manyview_test_0` sequences excluded (OD-D14-3).

### Acquisition sequence (once authorized)

1. Verify authorization records signed and transcribed.
2. Acquire only approved development sequences (the 100 listed).
3. Preserve source and file hashes (CRC32 + SHA-256 per member).
4. Apply single-valued-frame and duplicate screening.
5. Verify no leakage against training, calibration, pilot, holdout boundaries.
6. Generate mask-derived boxes using frozen mask-bbox-v1.
7. Recompute DINOv2 features (checkpoint `0b8b82f8…8c73`).
8. Produce new content-addressed training manifest.

**No holdout plaintext or annotations accessed at any step.**

---

## 5. Storage and licensing verification

### Storage

| Item | Value |
|---|---|
| Mask storage (current estimate) | ~2.1 GiB (existing) + ~0.14 GiB (expansion) |
| Recommended budget | 6.0 GiB (R-STORAGE) |
| Budget cap (bytes) | 6,442,450,944 |
| Expansion estimate (bytes) | ~136,000,000 (~0.13 GiB) |
| Under budget | Yes (<< 6.0 GiB) |
| Storage location | Approved local storage only; no redistribution |
| Retention | Versioned manifest + hash; original artifacts preserved |
| Authorization | R-STORAGE (pending signature) |

### Licensing (CC BY-NC 4.0 compliance)

| Item | Value |
|---|---|
| Source | CO3D v2 (Meta AI) |
| License | Non-commercial research license |
| Permitted use | Non-commercial academic research (G5-v2 development) |
| Prohibited use | Commercial use; redistribution of raw data |
| Compliance actions | License identifier recorded; permitted-use attestation; redistribution prohibition attestation |
| Authorization | R-LICENSING (pending signature) |

**Verification status:** Storage budget adequate; licensing terms to be confirmed and recorded
upon R-LICENSING signature. No redistribution performed or planned.

---

## 6. Updated comparator-freezing status

### Co-primary A — ADR-016 prior-only detector

| Item | Status |
|---|---|
| Algorithm id | `rhan-prior-only-detector/v1` |
| Implementation | `rhan_atlas/evaluation/prior_only.py` |
| Implementation hash | `594efbd2…c2a0ec` (full hash in preregistration) |
| Image dependence | None |
| Freezing status | **Specified; implementation unchanged; no freeze required (deterministic)** |

### Co-primary B — DINOv2 prototype flexible detector

| Item | Requirement | Status |
|---|---|---|
| Exact feature-extraction procedure | Frozen backbone, patch-token extraction, unit normalization | to verify |
| Prototype construction from training data only | Per-category mean unit tile inside train-partition GT boxes; no validation/pilot/holdout leakage | to verify |
| Flexible proposal generation | 12×12 × 3 scales, greedy NMS to 64; deterministic slot order | to verify |
| Fixed proposal count of 64 | Contract-checked per frame (S-05) | to verify |
| No calibration / tuning / selection using outcomes | Training-free code path | to verify (by construction) |
| Complete config/source/checkpoint/artifact provenance | Config hash, source hash, backbone hash (`0b8b82f8…8c73`), prototype artifact hash | to bind when authorized |

### Binding schedule

Final comparator artifact hashes bound in the preregistration once the development dataset and
training population are authorized and frozen. Until then: **specified but not frozen**.

### Shared-backbone limitation (disclosed)

If RHAN also uses DINOv2 ViT-B/14, the two arms share encoder weights, weakening comparison
independence. Recorded as a limitation; mitigations require a new owner decision (not adopted).

### Status summary

- Comparator specification: **OWNER-APPROVED (2026-12-01)**.
- Comparator implementation audit: **PENDING** (authorized dev dataset/training population needed).
- Comparator freeze: **NOT FROZEN** (hashes to bind when authorized).
- No substitution of another visual baseline without a new owner decision.

---

## 7. Revised training-readiness report

### Current state (unchanged)

| Field | Value |
|---|---|
| Status | `DRY_RUN_READY_NOT_TRAINED` |
| Gate | open; dry-run ready; not trained |
| Train frames | 76 |
| Validation frames | 160 |
| Sequences | 59 |
| Categories | 10 |
| Head | 64 queries, 504,837 params; deterministic forward; checkpoint hash `c50d9dccc…`; round-trip identical |
| Calibration | not fitted; guard refuses non-validation |
| D-10 gate | confirmed in force |

### Blockers for training

1. 76-frame train split inadequate for defensible training.
2. Expanded dev supervision not acquired (authorizations pending).
3. Comparator not frozen (implementation audit pending).
4. H-4 seal / custodian prerequisites: **COMPLETED** (H-0 owner-signed and verified; H-1 reserved; H-2 completed incl. Amendment 01; H-3 sealed and verified; H-4 encrypted custody receipt + custodian countersignature recorded). Historical `frozen:false` marker preserved in `G5_H0_FREEZE_CANDIDATE.json` as a schema marker; signed H-0 evidence is recorded in `G5_H0_SIGN_OFF_PACKAGE.md` (`OWNER-SIGN-OFF-H0-2026-11-29`) and `G5_H0_VERIFICATION.json` (`VERIFIED_REPRODUCIBLE_SIGNED`). The JSON artifact itself is not altered.

### Expected after authorized expansion (~800 train frames, 10 seq/cat)

- Train frames increase ~10×, supporting defensible training of the RHAN head and comparator.
- Category balance improves per-category variance estimates for S-02.
- Prototype coverage: all 10 categories retain train-partition prototypes (hardened).
- Training-readiness gate re-run with adequate frame counts; readiness moves from
  `DRY_RUN_READY_NOT_TRAINED` toward `TRAINABLE` **only after** authorization + acquisition +
  freeze.
- No claim of trained-model performance; readiness is a precondition, not evidence.

### D-10 scope (unchanged)

D-10 remains in force within its existing scope. Expansion confined to development training
split; no holdout data used for training, calibration, model selection or tuning. Holdout
source options and OD-D14 decisions unchanged.

---

## 8. Summary of blockers and next steps

### Current blockers

1. Authorizations not recorded (R-01, R-02, R-STORAGE, R-LICENSING unsigned) — **4/4 pending signature**.
2. Training not authorized operationally (waits for R-01..R-04 transcription into registry + comparator freeze).
3. Custody/holdout prerequisites: **COMPLETED** — H-0 owner-signed and verified; custodian Youssef Mekky assigned; H-1 reserved; H-2 completed (incl. Amendment 01); H-3 sealed and verified; H-4 encrypted custody receipt + custodian countersignature recorded. Historical `frozen:false` marker preserved in `G5_H0_FREEZE_CANDIDATE.json` (see §6a).
4. Comparator not frozen (audit + hash binding pending authorized dev dataset/training population).
5. No trained model (76 train frames; expansion not acquired).
6. Power unresolved (no pilot; bowl 7 below per-category floor).
7. G4 FAIL unchanged; U-01 OPEN; H-7/H-8 unauthorized.

### 6a. Custody / holdout readiness — verified status

| Step | Verified status | Evidence |
|---|---|---|
| H-0 | Owner-signed and verified | `G5_H0_SIGN_OFF_PACKAGE.md` (`OWNER-SIGN-OFF-H0-2026-11-29`, 2026-11-29T01:55:00Z); `G5_H0_VERIFICATION.json` (`VERIFIED_REPRODUCIBLE_SIGNED`); root `fab2fa6b…c7aad`, ranking `86154c44…91c8a` |
| H-1 | Completed (reserved) | `G5_HOLDOUT_RESERVATION.json` status `RESERVED`, 316 sequences, custodian Youssef Mekky |
| H-2 | Completed, incl. signed Amendment 01 | `G5_H2_AMENDMENT_01.json`; clean inventory `2cd9df7a…` (1,836 frames) |
| H-3 | Sealed and verified | `G5_HOLDOUT_SEALED.json` status `sealed`, 1,836 frames, `opened:false`, seal `209b95dc…` |
| H-4 | Encrypted custody receipt + custodian countersignature recorded | `G5_H4_CUSTODY_RECEIPT.json` (`CUSTODY_RECEIPT_RECORDED`); `G5_H4_CUSTODY_TRANSFER.json` (`COMPLETED`, countersigned by Youssef Mekky, 1,836/1,836 recovered, 0 mismatches) |

Historical schema marker: `G5_H0_FREEZE_CANDIDATE.json` retains `"frozen": false` and
`"owner_signature": null` as the **historical candidate artifact** (the candidate was prepared
and verified but never mutated to claim a freeze in-place). The actual signed H-0 evidence is
recorded in the detached sign-off package and verification JSON above; the candidate artifact
is intentionally not rewritten (do not alter historical custody/holdout artifacts).

### Execution order (after prerequisites)

1. Owner signs H-0 freeze candidate; name a custodian.
2. H-1/H-2/H-3/H-4: reserve, audit, seal holdout.
3. Record signed authorizations (R-01, R-02, storage, licensing) into registry.
4. Acquire expanded dev supervision under authorized scope; recompute features.
5. Re-run training readiness with expanded counts.
6. Audit and freeze DINOv2 prototype comparator (content hashes).
7. Train RHAN head + selected comparator (D-10 scope), versioned checkpoints.
8. Validation-only calibration.
9. Development pilot: paired per-sequence AP50 variance, surviving counts, MDE.
10. Quantify bowl/donut bootstrap concern with trained-model outputs.
11. Resolve bowl holdout count (D-14 reopen with uCO3D or proceed with 10 categories) before H-7.
12. Freeze preregistration (H-7) including both comparator hashes and compound rule.
13. Execute G5 once (H-8/H-9) under separate authorization.

### Still unauthorized (do not perform)

Expanded development-data acquisition until authorizations recorded; actual RHAN or comparator
training; validation calibration; H-7 preregistration; H-8 holdout opening; holdout plaintext
access; confirmatory G5 evaluation.

---

## 9. Provenance

- `G5_DEV_DATA_EXPANSION_AUTHORIZATION_PACKAGE.md` and
  `G5_DEV_DATA_EXPANSION_AUTHORIZATION_RECORDS.json` (signature-ready).
- `G5_DEV_EXPANSION_ACQUISITION_MANIFEST_FINAL.json` (exact 100 sequences).
- `G5_DECISION_PACKAGE_OPTION_B_2026-12-01.md`.
- `G5_OWNER_DECISION_RECORD_2026-12-01.md`.
- `ADR_016_AMENDMENT_001_COMPARATOR_CO_PRIMARY.md`.
- `G5_COMPARATOR_SPECIFICATION_OPTION_B.md`.
- `G5_COMPARATOR_STATISTICAL_ANALYSIS.md`.
- `G5_TRAINING_READINESS.json`.
- No commit. No Git commits. No architecture changes beyond the ADR amendment. No threshold
  or margin changes. No unrelated ADR modifications. No holdout access. No data acquired. No
  training performed.