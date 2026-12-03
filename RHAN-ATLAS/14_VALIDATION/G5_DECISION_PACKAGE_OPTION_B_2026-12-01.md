# G5 Decision Package — Option B Selected (2026-12-01)

**Status:** DECISION PACKAGE · **OWNER DECISION RECORDED (Option B)** · **G5 NOT RUN** ·
**NO DATA ACQUIRED** · **NO TRAINING** · **NO HOLDOUT OPENED** · **G4 FAIL (unchanged)** ·
**U-01 OPEN** · **No commit**
**Date:** 2026-12-01
**Owner:** FerrariKazu
**Supersedes as decision package:** `G5_DECISION_PACKAGE_2026-12-01.md` (pre-decision package;
retained as history).

---

## Part 1 — Custody verification

- Custody transfer **COMPLETED and independently verified** (Youssef-held archive).
- Transferred archive SHA-256 `2a2a61a24e45d8ac4c9d84fb52a757d9e2ff081ddf4ade9bbeec244efc9c9477`,
  size 131,505,850; receipt `494bb97f422ea064bd5709356f371a57271d1d13bc224f45037cf374a6e93c0a`.
- Original receipt `8411e6c0…` and original archive `cede2cfb…` preserved as provenance (not
  overwritten).
- Passphrase file `/tmp/h4_custody/passphrase.txt` **absent** (directory gone); reported without
  claiming secure erasure. Custodian-held passphrase never exposed.
- H-3 seal `209b95dc…`; H-2 clean inventory `2cd9df7a…`; 1,836/1,836 recovered, 0 mismatches.
- `G5_H4_CUSTODY_TRANSFER.json` validated (JSON ok) with `original_receipt_preserved` block.

## Part 2 — Comparator recommendation and owner decision

**Owner decision: Option B selected (2026-12-01).**

- Co-primary comparators: (1) ADR-016 prior-only detector; (2) DINOv2 prototype flexible detector.
- Patch-energy: diagnostic only, not co-primary.
- Compound acceptance: LCB95(Δ₁) > +0.10 AND LCB95(Δ₂) > +0.10, Δ₁ = RHAN − prior-only,
  Δ₂ = RHAN − DINOv2 prototype.
- Margin, alpha, power target, category set, S-02 aggregation unchanged.
- ADR-016 amendment authorized and implemented: `ADR_016_AMENDMENT_001_COMPARATOR_CO_PRIMARY.md`
  (ADR-016-AMD-001); ADR index updated.
- Comparator specification: `G5_COMPARATOR_SPECIFICATION_OPTION_B.md`.
- Statistical analysis: `G5_COMPARATOR_STATISTICAL_ANALYSIS.md` (IUT, joint power, small-category
  bootstrap).
- IUT: testing both components at one-sided α = 0.05 controls Type-I error for the all-must-pass
  decision; alpha is not divided by two.
- Joint power: unverified; planning illustration shows compound power materially below marginal
  power; no power claim made.

## Part 3 — Development-data expansion plan

- Eligible pool: amended audit clean set, 289 sequences, 1,836 frames, 10 categories (bowl 7).
- Proposed: 10 sequences × 8 frames per category ≈ 800 train frames, balanced by category.
- Bbox supervision: mask→box derived, recorded as derived; no category-only supervision.
- Provenance: per-frame manifest with content hashes (S-11).
- Storage: ~2.1 GiB masks, 6.0 GiB recommended budget.
- Leakage: sequence-disjoint; no holdout touch; deterministic selection by content hash.
- Train/calibration/pilot separation documented.
- Mask-box-v1 compatibility preserved.
- Expected readiness improvement: ~10× train frames; not yet trainable evidence.
- Package: `G5_DEV_DATA_EXPANSION_AUTHORIZATION_PACKAGE.md` + records JSON.
- Authorizations prepared (R-01, R-02, R-STORAGE, R-LICENSING) but **not granted**; pending
  signature.

## Part 4 — D-10 scope

- D-10 remains in force within its existing scope.
- Expansion confined to development training split; no holdout data used for training, calibration,
  model selection or tuning.
- Holdout source options and OD-D14 decisions unchanged.

## Part 5 — Training readiness

- Gate: open; dry-run ready; **not trained**.
- 76 train frames / 160 validation frames; 59 sequences; 10 categories.
- Head: 64 queries, 504,837 params; deterministic forward; checkpoint content hash
  `c50d9dccc…`; round-trip identical.
- Calibration guard refuses non-validation.
- Training blocked by: 76-frame train split and (previously) unselected comparator — comparator now
  selected by arrangement, but training still unauthorized pending authorizations and H-4 seal.
- Readiness improves after authorized expansion; re-run readiness gate then.

## Part 6 — Blockers and execution order

### Current blockers

1. **Authorizations not recorded:** data_use, annotation_acquisition, storage, dataset_licensing
   remain `not_recorded` in `G5_AUTHORIZATION_REGISTRY.json`. R-01/R-02 and storage/licensing
   records prepared but unsigned.
2. **Training not authorized operationally:** model_training granted at owner level (2026-11-29)
   but actual training waits for H-4 seal and technical prerequisites (H-0 signature, named
   custodian, H-1…H-4).
3. **Custody/holdout prerequisites COMPLETED:** H-0 owner-signed and verified (evidence:
   `G5_H0_SIGN_OFF_PACKAGE.md`, `G5_H0_VERIFICATION.json`); custodian Youssef Mekky assigned;
   H-1 reserved; H-2 completed (incl. Amendment 01); H-3 sealed and verified; H-4 encrypted
   custody receipt + custodian countersignature recorded. Historical `frozen:false` marker
   preserved in `G5_H0_FREEZE_CANDIDATE.json` (not rewritten).
4. (Superseded) H-0 freeze candidate no longer pending — signed evidence recorded detached.
5. (Superseded) H-2/H-3/H-4 executed — holdout sealed and not opened.
6. **Comparator not frozen:** implementation audit and content-hash binding pending authorized
   dev dataset/training population.
7. **No trained model:** 76 train frames inadequate; expansion not acquired.
8. **Power unresolved:** no pilot, no frozen n; bowl 7 below per-category floor.
9. **G4 FAIL unchanged:** blocks claiming a G5 PASS under cumulative acceptance, not execution.
10. **U-01 OPEN.**
11. **H-7/H-8 unauthorized:** preregistration not frozen; holdout not opened.

### Execution order (authorized steps only after prerequisites)

1. Owner signs H-0 freeze candidate; name a custodian.
2. H-1/H-2/H-3/H-4: reserve, audit, seal holdout (custody controls).
3. Record signed authorizations (R-01, R-02, storage, licensing) into the registry.
4. Acquire expanded dev supervision under authorized scope; recompute features.
5. Re-run training readiness with expanded counts.
6. Audit and freeze DINOv2 prototype comparator (content hashes).
7. Train RHAN head + selected comparator (D-10 scope), versioned checkpoints.
8. Validation-only calibration.
9. Development pilot: paired per-sequence AP50 variance, surviving counts, MDE under OD-D14-6.
10. Quantify bowl/donut bootstrap concern with trained-model outputs.
11. Resolve bowl holdout count (D-14 reopen with uCO3D or proceed with 10 categories) before H-7.
12. Freeze preregistration (H-7) including both comparator hashes and compound rule.
13. Execute G5 once (H-8/H-9) under separate authorization.

### Still unauthorized (do not perform)

Expanded development-data acquisition until authorizations recorded; actual RHAN or comparator
training; validation calibration; H-7 preregistration; H-8 holdout opening; holdout plaintext
access; confirmatory G5 evaluation.

---

## Provenance

- `G5_DECISION_PACKAGE_2026-12-01.md` (pre-decision package).
- `G5_OWNER_DECISION_RECORD_2026-12-01.md`.
- `ADR_016_AMENDMENT_001_COMPARATOR_CO_PRIMARY.md`.
- `G5_COMPARATOR_SPECIFICATION_OPTION_B.md`.
- `G5_COMPARATOR_STATISTICAL_ANALYSIS.md`.
- `G5_DEV_DATA_EXPANSION_AUTHORIZATION_PACKAGE.md`.
- No commit. No Git commits. No architecture changes beyond the ADR amendment. No threshold or
  margin changes. No unrelated ADR modifications.