# G5 Phase 6 — Owner Review Report (2026-12-01)

**Status:** STOP FOR OWNER REVIEW · **NO TRAINING PERFORMED** · **NO ACQUISITION PERFORMED** ·
**NO HOLDOUT OPENED** · **NO H-7/H-8** · **NO COMMIT**
**Date:** 2026-12-01
**Amendment:** ADR-016-AMD-001 (Option B co-primary comparators) — unchanged.

---

## 1. Four authorization statuses and supporting evidence

Records: `G5_DEV_DATA_EXPANSION_AUTHORIZATION_RECORDS.json` (signature-ready, 0/4 signed).
Transcription into `G5_AUTHORIZATION_REGISTRY.json` occurs only after signature. Existing
registry categories `data_use`, `annotation_acquisition`, `storage`, `dataset_licensing`
remain `not_recorded`.

| Request | Category | Subject | Approving party | Exact scope | Signature required | Evidence to retain | Status |
|---|---|---|---|---|---|---|---|
| R-01 | data_use | co3d-v2-development-expansion | Project owner (FerrariKazu); institutional aspect covered by professor permission (R-04 reclassification, 2026-11-29) | CO3D v2 dev data use for G5-v2 under non-commercial academic research; expansion training population only; no holdout use; sequence-disjoint split preserved | Owner signature on R-01 instrument (identity, role, date, scope); transcription into registry | Signed R-01 instrument; scope attestation; professor-permission reference | **PREPARED_PENDING_SIGNATURE (unsigned)** |
| R-02 | annotation_acquisition | mask-and-box-supervision-expansion | Project owner (FerrariKazu); annotator identity recorded per frame | Annotation/mask acquisition for the frozen dev subset; mask→box derived, recorded as derived supervision; provenance per frame | Owner signature on R-02 instrument; transcription into registry | Signed R-02 instrument; annotator/source/date/method per frame; derived-supervision attestation | **PREPARED_PENDING_SIGNATURE (unsigned)** |
| R-STORAGE | storage | expanded-mask-storage | Project owner (FerrariKazu) | Local storage of expanded mask set under approved budget; recommended 6.0 GiB (estimate ~2.1 GiB masks) | Owner signature on storage authorization; transcription into registry | Signed storage instrument; approved storage-location attestation; budget-cap attestation; retention policy (versioned manifest + hash; originals preserved) | **PREPARED_PENDING_SIGNATURE (unsigned)** |
| R-LICENSING | dataset_licensing | co3d-v2-license-confirmation | Project owner (FerrariKazu) + license holder (Meta AI CO3D v2 non-commercial research license) | Confirm non-commercial research license terms for the expanded subset; record license identifier and permitted use | Owner signature confirming license terms recorded; transcription into registry | Signed licensing instrument; license identifier; permitted-use attestation; redistribution-prohibition attestation | **PREPARED_PENDING_SIGNATURE (unsigned)** |

**Gating:** Acquisition is BLOCKED until all four are signed and transcribed. No institutional
approvals, signatures or permissions have been invented. `signature_readiness: NOT_SIGNED (0/4)`.

## 2. Final development sequence and frame counts

Source: `G5_DEV_EXPANSION_ACQUISITION_MANIFEST_FINAL.json` (manifest SHA-256
`44b1102bd97b700c63000107737f4c7d7431b2c9c0e9a8ea0ef2a2b3d7d85632`).

| Item | Count |
|---|---:|
| Final training sequences (total) | 100 |
| Final training sequences per category | 10 (×10 categories) |
| Frames per sequence | 8 |
| Final training frames | 800 |
| Existing retained train sequences | 19 |
| Newly added sequences | 81 |
| Calibration sequences (unchanged, separate) | 20 |
| Pilot sequences (unchanged, separate) | 20 |
| Holdout sequences (sealed, not touched) | 316 (primary) / 194 (sensitivity) |
| Categories | 10 (bowl retained) |

The 100 manifest sequences represent the **complete final training population** (including
the 19 retained existing train sequences, re-verified via content-hash dedup, not re-downloaded),
not 100 additional sequences. Calibration (20) and pilot (20) populations remain strictly
separate and are excluded from the training manifest.

## 3. Acquisition and integrity results

**Status: NOT PERFORMED.** Acquisition remains blocked pending the four authorization
signatures (Phase 3). No development data was acquired, no masks downloaded, no annotations
created, no features extracted in this phase. The manifest is prepared
(`status: PREPARED_PENDING_AUTHORIZATION`, `acquisition_status: NOT_AUTHORIZED`). Source
archive references and per-file hashes are specified in the manifest but not yet verified
against acquired bytes.

## 4. Leakage and duplicate audit results

**Status: PLANNED / NOT EXECUTED** (gated by authorization). Controls specified in the
leakage/duplicate-control plan:

- Sequence-disjoint split preserved; expansion adds train sequences only.
- No holdout touch (D-10 in force).
- No pilot reuse as confirmatory.
- Deterministic selection by content hash; no post-hoc selection.
- Manifest hash recorded before evaluation.
- Near-duplicate audit before admission; single-valued frames recorded as non-evidential but
  retained.
- Known same-object groups (`apple_12_108_643__12_104_640`, `orange_120_14053_27893__120_14058_28338`)
  verified not to straddle splits.
- Cross-split content-duplicate audit required (empty result).
- Quarantined sequences excluded; many-view sequences excluded (OD-D14-3).

**Result:** not yet executed; no leakage findings to report. Historical dev split manifest
already records `cross_split_content_duplicates.count = 0` for the current acquired set.

## 5. Supervision and feature provenance

**Status: SPECIFIED / NOT YET DERIVED.**

- Box derivation: mask-bbox-v1 (frozen; rule SHA-256 `9eb0087fb9b4887cb3a8439edd6bc4752cec9aae435c1a422c36d752f6a4d8e1`).
- Provenance: derived (mask→box), recorded per frame; no category-only labels; no frames
  without masks admitted.
- Per-frame fields: sequence_id, frame_id, category, box, partition, mask_path, mask_sha256,
  frame_sha256, source_archive, annotation_provenance, derived_from_mask.
- DINOv2 features: to be extracted with checkpoint `0b8b82f8…8c73` after acquisition.
- Current acquired dev set: 702 frames total (76 train / 160 validation), 59 sequences.

## 6. Both comparator freezing results

### Co-primary A — ADR-016 prior-only detector
- Algorithm id: `rhan-prior-only-detector/v1`; implementation `rhan_atlas/evaluation/prior_only.py`;
  hash `594efbd2…c2a0ec`.
- Image dependence: none. Status: **Specified; implementation unchanged; no freeze required
  (deterministic)**. Verified.

### Co-primary B — DINOv2 prototype flexible detector
- Status: **Specified but NOT frozen.** Implementation audit, feature-extraction freeze,
  training-only prototype construction, flexible-proposal procedure (12×12 × 3 scales, greedy
  NMS to 64), and hash binding (config/source/checkpoint `0b8b82f8…8c73`/prototype artifact)
  remain to verify and bind once the authorized dev dataset and training population exist.
- Shared-backbone limitation disclosed (if RHAN also uses DINOv2 ViT-B/14).

Compound acceptance criterion (unchanged): **LCB95(Δ₁) > +0.10 AND LCB95(Δ₂) > +0.10**,
Δ₁ = RHAN − prior-only, Δ₂ = RHAN − DINOv2 prototype. IUT; alpha not divided by two.

## 7. Revised RHAN training readiness

Source: `G5_TRAINING_READINESS_REVISED_2026-12-01.md`.

| Field | Value |
|---|---|
| Status | `DRY_RUN_READY_NOT_TRAINED` |
| Gate | open; dry-run ready; not trained |
| Train frames (current) | 76 |
| Validation frames | 160 |
| Sequences | 59 |
| Categories | 10 |
| Head | 64 queries, 504,837 params; deterministic forward; checkpoint hash `c50d9dccc…`; round-trip identical |
| Calibration | not fitted; guard refuses non-validation |
| D-10 gate | confirmed in force |

Blockers for training:
1. 76-frame train split inadequate for defensible training.
2. Expanded dev supervision not acquired (authorizations pending).
3. Comparator not frozen (implementation audit pending).
4. ~~H-0/H-1…H-4 prerequisites not fully executed~~ → **COMPLETED** (H-0 owner-signed and
   verified; H-1 reserved; H-2 completed incl. Amendment 01; H-3 sealed and verified; H-4
   encrypted custody receipt + custodian countersignature). Historical `frozen:false` marker
   preserved in `G5_H0_FREEZE_CANDIDATE.json`.

Expected after authorized expansion (~800 train frames, 10 seq/cat): train frames increase ~10×;
category balance improves S-02 variance estimates; prototype coverage hardened; readiness moves
toward `TRAINABLE` only after authorization + acquisition + freeze. No claim of trained-model
performance.

## 8. Custody / holdout readiness — verified status

| Step | Verified status | Evidence |
|---|---|---|
| H-0 | Owner-signed and verified | `G5_H0_SIGN_OFF_PACKAGE.md` (`OWNER-SIGN-OFF-H0-2026-11-29`, 2026-11-29T01:55:00Z); `G5_H0_VERIFICATION.json` (`VERIFIED_REPRODUCIBLE_SIGNED`); root `fab2fa6b…c7aad`, ranking `86154c44…91c8a` |
| H-1 | Completed (reserved) | `G5_HOLDOUT_RESERVATION.json` status `RESERVED`, 316 sequences, custodian Youssef Mekky |
| H-2 | Completed, incl. signed Amendment 01 | `G5_H2_AMENDMENT_01.json`; clean inventory `2cd9df7a…` (1,836 frames) |
| H-3 | Sealed and verified | `G5_HOLDOUT_SEALED.json` status `sealed`, 1,836 frames, `opened:false`, seal `209b95dc…` |
| H-4 | Encrypted custody receipt + custodian countersignature recorded | `G5_H4_CUSTODY_RECEIPT.json` (`CUSTODY_RECEIPT_RECORDED`); `G5_H4_CUSTODY_TRANSFER.json` (`COMPLETED`, countersigned by Youssef Mekky, 1,836/1,836 recovered, 0 mismatches) |

Historical schema marker: `G5_H0_FREEZE_CANDIDATE.json` retains `"frozen": false` and
`"owner_signature": null` as the historical candidate artifact (prepared and verified but not
mutated in place). The actual signed H-0 evidence is recorded in the detached sign-off package
and verification JSON; the candidate artifact is intentionally not rewritten (no historical
custody/holdout artifact altered). Passphrase file `/tmp/h4_custody/passphrase.txt` absent;
no secure-erasure claim made.

## 9. Remaining blockers

1. Authorizations unsigned (R-01, R-02, R-STORAGE, R-LICENSING) — 0/4; acquisition blocked.
2. Comparator not frozen (audit + hash binding pending authorized dev dataset/training population).
3. No trained model (76 train frames; expansion not acquired).
4. Power unresolved (no pilot; bowl 7 below per-category floor).
5. G4 FAIL unchanged; U-01 OPEN.
6. H-7/H-8 unauthorized (preregistration not frozen; holdout not opened).
7. Bowl holdout count (7) and donut (14) small-category bootstrap concern carried forward.

## 10. Stop for owner review

No training, acquisition, calibration, H-7, H-8, holdout opening, or confirmatory G5
evaluation was performed. Next step requires owner confirmation of training readiness under
the existing D-10 authorization after the four authorizations are signed, acquisition
completed, and both comparators frozen. No Git commits, architecture changes, threshold
changes, or unrelated ADR modifications were made.

---

## Provenance

- `G5_DEV_DATA_EXPANSION_FINALIZATION_PACKAGE_2026-12-01.md`
- `G5_DEV_DATA_EXPANSION_AUTHORIZATION_RECORDS.json`
- `G5_DEV_EXPANSION_ACQUISITION_MANIFEST_FINAL.json`
- `G5_DECISION_PACKAGE_OPTION_B_2026-12-01.md`
- `G5_TRAINING_READINESS_REVISED_2026-12-01.md`
- `G5_H0_SIGN_OFF_PACKAGE.md`, `G5_H0_VERIFICATION.json`, `G5_HOLDOUT_RESERVATION.json`,
  `G5_HOLDOUT_SEALED.json`, `G5_H4_CUSTODY_RECEIPT.json`, `G5_H4_CUSTODY_TRANSFER.json`
- No commit.
