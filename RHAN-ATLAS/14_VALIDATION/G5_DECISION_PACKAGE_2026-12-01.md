# G5 Decision Package — 2026-12-01

**Owner:** FerrariKazu
**Custodian:** Youssef Mekky
**Status:** DECISION PACKAGE ONLY — ANALYSIS / PREPARATION. No training, no comparator
selection, no data acquisition, no ADR-016 change, no threshold/margin change, no H-7, no H-8,
no holdout plaintext access, no confirmatory G5 evaluation. G5 remains NOT RUN.
**Predecessors:** `G5_EXECUTION_REPORT_2026-11-29.md` (H-3/H-4 addendum),
`G5_H4_CUSTODY_TRANSFER.json` (COMPLETED), `G5_COMPARATOR_AUDIT.md`,
`G5_COMPARATOR_DEV_BENCHMARK.md`, `G5_TRAINING_READINESS.json`.

---

## 1. Updated custody-transfer verification

### 1.1 Transferred custody copy (Youssef-held) — verified

| Property | Value |
|---|---|
| Archive path | `~/youssef_custody/h4_archive.tar.gz.gpg` |
| Size | 131,505,850 bytes |
| SHA-256 | `2a2a61a24e45d8ac4c9d84fb52a757d9e2ff081ddf4ade9bbeec244efc9c9477` |
| Encryption | GPG symmetric AES-256, verified (`gpg --list-packets`, cipher 9, no pubkey packet) |
| Passphrase | entered directly by Youssef; never written to disk; never handled by owner or agent |
| Recovery | 1,836 / 1,836 files |
| Hash mismatches | 0 |
| Bound to | H-3 seal `209b95dc8f5745890a52b73c53c5fcc3a3a7ac3d63fabcd9805b615213e6b8fb`; H-2 clean inventory `2cd9df7a08df4e04fe1a69a1efbfd6886cace631c7118b1c5cdddb59db602efe` |
| H-4 receipt SHA-256 | `494bb97f422ea064bd5709356f371a57271d1d13bc224f45037cf374a6e93c0a` |
| Transfer record | `G5_H4_CUSTODY_TRANSFER.json` — status `COMPLETED`, countersigned by Youssef Mekky at `2026-12-01T08:20:07Z` |
| Erasure guarantee | `not_claimed` (no secure-erasure claim) |
| Access log append | none (H-8-restricted log untouched) |

### 1.2 Original H-4 receipt preserved (not overwritten)

The original (pre-transfer) H-4 receipt is preserved as provenance and was not overwritten:

| Property | Value |
|---|---|
| Original receipt SHA-256 | `8411e6c0ad011f8f69d2a704b9566ade0f333a41c8b24f25c56c16f5d15e0c1d` |
| Original archive SHA-256 | `cede2cfb5b3410aa8913212b473818080213cf8505e6f6b9b97cb6ad54ebb797` |
| Original archive size | 131,506,013 bytes |
| Status | superseded by transferred custody copy; provenance recorded in `G5_H4_CUSTODY_TRANSFER.json` (`original_receipt_preserved`) and in `G5_EXECUTION_REPORT_2026-11-29.md` |

### 1.3 Former owner-local passphrase file

`/tmp/h4_custody/passphrase.txt` (and its parent directory) is **not present** on this machine.
The directory `/tmp/h4_custody/` does not exist. The file was removed prior to the final
interactive re-encryption (no passphrase file was created on re-encryption). Removal is reported
without any claim of secure erasure. The custodian's passphrase was not accessed, requested, or
exposed at any point.

### 1.4 Custody verdict

Custody transfer is **COMPLETE and independently verified**. Owner never held the passphrase.
No holdout plaintext, mask, label, or annotation was accessed. `erasure_guarantee` remains
`not_claimed`.

---

## 2. Comparator recommendation and exact owner decision required

### 2.1 Comparators under consideration

| Comparator | Image-conditioned | Training | Dev AP50 (fixed 8×8 tiles) | Dev AP50 (flexible boxes) |
|---|---|---|---:|---:|
| ADR-016 prior-only detector | No | None | 0.000 | — |
| DINOv2 patch-energy detector (proposed) | Yes (crude saliency) | None | 0.000 | 0.027 |
| DINOv2 prototype (training-free) | Yes | None | — | 0.164 [0.098, 0.237] |
| Proposed RHAN detection head | Yes | Supervised (blocked) | not yet trained | not yet trained |

### 2.2 Why ADR-016 prior-only has zero AP50

The prior-only comparator emits a fixed 8×8 tile grid with scores `1 − slot/128` that do not
depend on the image. The fixed tile grid has a maximum possible IoU of about 0.25 against the
development boxes; observed best IoU is 0.135. AP50 is therefore identically zero for **any**
scoring signal on this box prior. This is a property of the box prior, not of image evidence:
the comparator cannot localize, and beating it demonstrates only that the candidate exceeds a
constant floor. Its AP50 is a property of the ground-truth box distribution and the evaluator.

### 2.3 Patch-energy is not a viable comparator

Patch-energy scores fixed tiles by mean DINOv2 patch-token L2 norm. Fixed-tile AP50 is 0.000
(same box-prior ceiling). Allowing flexible boxes raises it only to 0.027 (top-1 hit@0.5 = 1.9%).
The energy signal ranks textured regions, not the object. **Recommendation: do not adopt
patch-energy as the comparator** (per `G5_COMPARATOR_DEV_BENCHMARK.md`).

### 2.4 A credible visual baseline exists

The training-free DINOv2 prototype (per-category mean unit tile inside train GT boxes, 64 flexible
boxes) reaches AP50 0.164 (95% CI [0.098, 0.237]), best IoU 0.559, ~6× the flexible
patch-energy AP50. It is still weak (13.1% top-1 hit), expected from a prototype with no box
regression and 76 training frames. Per-category AP50 ranges from 0.005 (cake) to 0.471 (bottle).

### 2.5 Option A vs Option B

**Option A (recommended, smallest change).** Keep the prior-only detector as the ADR-designated
**primary** comparator and gate reference. **Add** the image-conditioned proposal grid as a
**mandatory reported diagnostic** on the same population (pooled / frame-macro / sequence-mean
diagnostics). Pass rule unchanged. No ADR-016 amendment, no margin change. The report states
plainly that the gate is against a prior and that the image-conditioned comparison is diagnostic.

**Option B (stronger claim, larger change).** Make the image-conditioned proposal grid a
**co-primary** comparator and require the candidate to beat **both** references by the same
margin (+0.10). Compound acceptance rule; changes the approved comparator and the gate.

### 2.6 Implications

| Dimension | Option A | Option B |
|---|---|---|
| Scientific validity | Preserves reproducibility and immunity to training stochasticity; gate is a weak floor but honestly labelled | Stronger localization claim; requires a genuinely image-conditioned reference |
| Confirmatory claims | "Candidate exceeds a constant prior by +0.10" — true but narrow | "Candidate exceeds both a prior and an image-conditioned reference by +0.10" — stronger |
| Compound success criteria | Single gate (AP50 Δ > +0.10 vs prior) | Two gates (vs prior AND vs image-conditioned), both must pass |
| Multiple-comparison / error control | Single paired analysis; no alpha allocation needed | Two paired analyses; alpha must be allocated or both reported with adjusted intervals |
| Frozen S-09 (+0.10 margin) | Unchanged | Unchanged (same margin applied to both) |
| Required ADR / preregistration changes | None (diagnostic only) | ADR-016 amendment + new owner decision + prereg binding both comparator hashes and both paired analyses |
| Shared-backbone caveat | Recorded (DINOv2 weights shared if prototype used) | Recorded; weakens independence of comparison |

### 2.7 Recommendation

**Recommend Option A** as the strongest scientifically defensible arrangement that does not
overclaim and does not silently alter an approved decision. Option B is admissible only if the
owner explicitly wants the stronger localization claim and accepts the compound gate, the ADR-016
amendment, and the additional preregistration bindings. Neither option changes the +0.10 margin
(D-02), the category set, or the acceptance rule.

### 2.8 Exact owner decision required (record before any comparator training)

> **Decision required:** Select **Option A** or **Option B** for the confirmatory comparator
> arrangement. If Option B is selected, an ADR-016 amendment and a preregistration update binding
> both comparator hashes and both paired analyses must be completed before training. No comparator
> may be selected, trained, or wired into the evaluator until this decision is recorded. The
> prior-only comparator remains primary until then.

---

## 3. Development-data expansion plan (auditable proposal; no data acquired)

### 3.1 Current state (insufficient)

| Split | Sequences | Frames | Notes |
|---|---:|---:|---|
| Train | 19 | 76 | 2 sequences/category (sandwich: 1); ~4 frames/sequence |
| Calibration | 20 sequences | 80 frames | validation partition only |
| Pilot | 20 sequences | 80 frames | validation partition only |
| Total features | 59 sequences | 236 frames | 10 categories, all present |

Annotations: 702 records (train 222, validation 480); 3 partitions (train/validation/test);
0 excluded sequences. Supervision is mask-derived (box_provenance `derived`, rule_sha256
`9eb0087fb9b4887cb3a8439edd6bc4752cec9aae435c1a422c36d752f6a4d8e1`, frozen as mask-bbox-v1).

The 64-query head (504,837 params) cannot be defensibly trained on 76 frames / ~2.2 frames per
query. The dev benchmark explicitly flags this as a blocker.

### 3.2 Eligible development sequences and additional annotated frames

Eligible source: CO3D v2 **development** sequences not among the 1,019 exposed sequences, with
cached mask archives. Storage estimate shows per-category development capacity:

| Category | Development sequences (cached) | Development mask frames |
|---|---:|---:|
| apple | 108 | 16,185 |
| banana | 100 | 17,854 |
| bottle | 110 | 17,186 |
| bowl | 100 | 18,022 |
| cake | 100 | 17,770 |
| cup | 100 | 17,605 |
| donut | 100 | 17,578 |
| orange | 99 | 16,186 |
| sandwich | 100 | 17,296 |
| vase | 100 | 18,012 |
| **Total** | **~1,007** | **~173,694** |

These are development-only sequences; none are confirmatory-eligible. Expansion draws only from
this pool.

### 3.3 Proposed training population and per-category distribution

Proposal (subject to owner authorization of scope and budget):

- Add train sequences to reach **10 sequences per category** (from current 2, sandwich 1), i.e.
  +8 per category (+9 sandwich), drawn from the development pool, sequence-disjoint from existing
  train/calibration/pilot.
- Sample **8 frames per sequence** (vs current 4) to improve within-sequence variance, giving
  ~80 train frames/category and ~800 train frames total (vs 76).
- Keep calibration (20 sequences / 80 frames) and pilot (20 sequences / 80 frames) unchanged;
  do not rebalance them with new sequences (avoids leakage and invalidates the pilot's variance
  estimate).
- Bowl: raise from 2 to 10 train sequences to address the small-category bootstrap concern.

### 3.4 Available bounding-box supervision and provenance

- Source: CO3D v2 per-frame masks (`masks/*.png` in cached archives).
- Derivation: frozen mask-bbox-v1 rule (rule_sha256 `9eb0087f...`), producing (cx, cy, w, h)
  normalized boxes; box_provenance `derived`.
- Provenance per record: `sequence_id`, `frame_id`, `category`, `box`, `mask_sha256`,
  `annotation_sha256`, `rule_sha256`, `partition`, `source` (archive name).
- No native CO3D bounding boxes are used; derived boxes are content-addressed and distinct from
  any native annotation.

### 3.5 Storage and annotation requirements

- Masks: ~2.1 GiB estimated (measured basis), 6.0 GiB recommended budget (PNG variance + retries).
- Metadata/annotations: ~1.3 GiB observed; largely cached.
- Feature re-extraction: 8×8 tile-mean DINOv2 features (64×768, float32, compressed npz) for each
  new frame; backbone-only forward pass, no head.
- Compute: one consumer GPU (RTX 4060, 8 GB); backbone inference ~53 img/s measured; head dry
  pass already verified.

### 3.6 Sequence and physical-object leakage prevention

- Sequence-disjoint splits enforced by canonical rule `sha256(salt|sequence_id)` mod 100
  (salt `g5-dev-split-v1`); <70 train, <85 calibration, else pilot.
- New sequences assigned by the same rule; cannot be placed to favour training.
- Same-object groups enumerated and verified not to straddle splits (e.g. apple
  `12_108_643`/`12_104_640`, orange `120_14053_27893`/`120_14058_28338`); new additions must
  be checked against known same-object pairs.
- Quarantined sequences (`120_14058_28338`, `12_104_640`) forbidden in any future manifest.
- Physical-object independence cannot be fully guaranteed (CO3D has no object identity); the
  near-duplicate audit is the only detection mechanism. Propose applying the same single-valued-frame
  exclusion and pHash/DINOv2 screening to dev additions before use.
- Cross-split content-duplicate check (byte-identical masks/images) must be re-run; currently 0.

### 3.7 Training / calibration / pilot separation

- Train: detection-head training only.
- Calibration: post-hoc temperature fitting on validation frames only (guard refuses non-validation).
- Pilot: exploratory power/variance only; never training.
- New sequences go to train only; calibration and pilot populations frozen to preserve their
  variance estimates and avoid leakage.

### 3.8 Compatibility with frozen mask-bbox-v1

- No change to the mask-to-box rule (rule_sha256 unchanged). Derived boxes remain `derived`.
- Same CO3D mask source and same derivation path; only more sequences/frames.
- Feature spec unchanged (cls + 8×8 tile features, resize-518, ImageNet normalize).

### 3.9 Expected improvement in training readiness

- Train frames: 76 → ~800 (10×); per-category: 6–12 → ~80.
- Per-query supervision: ~2.2 → ~12.5 frames/query (still modest but defensible for a small head).
- Bowl: 2 → 10 train sequences (addresses small-category bootstrap concern).
- Enables a real training run and a meaningful pilot σ estimate; currently impossible.

### 3.10 Is expansion within existing D-10 or does it require an additional owner decision?

**Not within existing D-10 alone.** D-10 (`model_training`) authorizes training the RHAN head and
the formally selected comparator on the **approved development training split**, validation-only
calibration, versioned checkpoints, and preservation of frozen checkpoints. It does not authorize
acquiring new development sequences/masks or expanding the split. The following are currently
`not_recorded` in the authorization registry:

- `data_use` (CO3D v2 development use)
- `annotation_acquisition` (mask/annotation download + storage)
- `dataset_licensing` (CC BY-NC 4.0 compliance)
- `storage` (approved location, byte budget, retention)

Therefore, expansion requires an **additional owner/institutional decision** (R-01 data use +
storage, R-02 annotation/mask acquisition, storage budget) before any data is acquired or the
split is changed. D-10 permits training once a comparator is selected and data are sufficient.

---

## 4. D-10 scope assessment

### 4.1 What D-10 grants (granted 2026-11-29 by owner FerrariKazu)

- Training the RHAN detection head and the **formally selected** comparator.
- Validation-only calibration.
- New versioned, content-addressed checkpoints with provenance and SHA-256.
- Preservation of previously frozen checkpoints.
- Subject: `rhan-detection-head`; restrictions: development training split only; confirmatory
  holdout never used for training/calibration/selection/tuning; training and calibration wait for
  H-4 seal; no holdout access.

### 4.2 What D-10 does not grant

- Selecting or changing the confirmatory comparator (owner-level, pending — see §2.8).
- Acquiring expanded development data (requires R-01/R-02/storage — see §3.10).
- Constructing, sealing, or opening the confirmatory holdout (separate `confirmatory_holdout`
  grant exists, but H-7/H-8 remain unauthorized).
- Publishing or uploading (publication_authorized = false, upload_authorized = false).

### 4.3 Current training authorization status

- D-10 is granted and H-4 is confirmed, so the D-10 gate (H-0 signed + H-4 confirmed + mask rule
  frozen) is **open** (`refusal: null`, `gate_closed: false`).
- However, training has **not** been executed: the development train split (76 frames) is
  inadequate for a 64-query head, and no comparator has been selected. Training remains blocked
  until both are resolved under authorized scope.

---

## 5. Updated training-readiness assessment

Source: `G5_TRAINING_READINESS.json` (re-run basis), `rhan_atlas/training/detector.py`.

| Item | Value |
|---|---|
| Status | `DRY_RUN_READY_NOT_TRAINED` |
| Gate | open: H-0 signed = true, H-4 seal confirmed = true, mask rule frozen = true, refusal = null, gate_closed = false |
| Head | QueryDetectorHead, 64 queries, 8×8 token grid, 504,837 parameters |
| Deterministic forward | true |
| Shape check | true (logits (B, 64), boxes (B, 64, 4)) |
| Loss finite | true (total 3.7205; objectness 0.1286, l1 0.2630, giou 1.1382) |
| Checkpoint content hash | `c50d9dccc71e41844df964b7a1346a0018c4f2ee0b094c542d1605644f20b28c` |
| Round trip | identical (reloaded hash matches; reload-equal true) |
| Calibration guard | refuses non-validation partitions (true) |
| Calibration fitted | false (validation-only, H-4-gated) |
| Population | 236 features = 76 train / 160 validation (calibration + pilot) |
| Scope | dry forward pass, L_det, checkpoint round trip, calibration guard, D-10 gate only; no optimizer step, no parameter update, no calibration fit, no training, no holdout access |

### 5.1 Readiness blockers

1. **Data shortfall:** 76 train frames across 19 sequences (~4 frames/sequence) is far too little
   for a 64-query head. Expansion plan in §3 is required and not yet authorized.
2. **Comparator not selected:** no comparator has been chosen or trained (§2.8 decision pending).
3. **No pilot σ:** without trained models, no paired per-sequence AP50 variance; n cannot be frozen.

Readiness remains `DRY_RUN_READY_NOT_TRAINED`. No training has been or will be executed under
this package.

---

## 6. Remaining blockers and recommended execution order

### 6.1 Blockers

1. **Comparator owner decision pending** (Option A vs B); no comparator selected; no ADR-016
   change. (§2.8)
2. **Development-data expansion not authorized** (data_use / annotation_acquisition / storage /
   licensing all `not_recorded`); 76 train frames insufficient. (§3.10)
3. **Bowl holdout count = 7 sequences** (below 10). This is a pre-registered consequence of the
   frozen audit (OD-D14-6); it does **not** justify relaxing a threshold or dropping the category.
   D-14 reopen clause must be addressed before sealing; retain all ten categories (no bowl
   discard). (carried forward)
4. **Small-category bootstrap coverage concern** for bowl (7) and donut (14) under S-02
   category-balanced macro and S-09 LCB. Requires actual trained-model pilot results to quantify;
   cannot be resolved by analysis alone.
5. **Statistical feasibility:** n not frozen; requires pilot σ. At full pool (316) with σ ≈ 0.30,
   MDE ≈ 0.14 above the +0.10 margin; if the true effect is smaller, the study reports a null.
   Margin is not reduced. (OD-D14-6 applies if infeasible.)
6. **H-7 / H-8 unauthorized:** holdout not opened; confirmatory G5 not run; no preregistration
   frozen.
7. **Passphrase custody:** completed and verified; no secure-erasure claim made.

### 6.2 Recommended execution order

1. **Owner records comparator decision** (Option A recommended) per §2.8.
2. **Owner/institution grants R-01 (data use + storage), R-02 (mask acquisition), storage budget,
   licensing** and clarifies D-10 scope for expansion (§3.10).
3. **Acquire expanded dev supervision** under authorized scope only; recompute features; re-run
   training readiness (§3).
4. **Train RHAN head + selected comparator** (D-10), versioned checkpoints, validation-only
   calibration (§5).
5. **Dev pilot:** paired per-sequence AP50 variance, surviving category counts, compute n or
   report MDE (OD-D14-6 if infeasible); quantify bowl/donut bootstrap concern (§6.1.4).
6. **Resolve bowl holdout count** (D-14 reopen with uCO3D or proceed with 10 categories) before
   H-7; retain all ten categories.
7. **Freeze preregistration (H-7)** and execute G5 once (H-8/H-9) — requires separate
   authorization not granted by this package.

### 6.3 Frozen constraints preserved (not changed by this package)

- S-02 category-balanced macro aggregation.
- S-09 superiority margin +0.10.
- Existing alpha and power requirements.
- All ten categories (no bowl discard).
- OD-D14-6 (report attainable power/MDE if infeasible; do not relax margin/alpha/category/inference).
- Seven-sequence bowl limitation carried forward.
- Small-category bootstrap coverage concern carried forward.

---

## Boundaries respected

This package is analysis, audit, and preparation only. It does **not**:
- begin model training;
- select or change the confirmatory comparator;
- acquire expanded development data or change the approved split;
- change ADR-016 or the frozen evaluation procedure;
- execute H-7;
- open H-8 or access holdout plaintext;
- run confirmatory G5 evaluation.

No Git commits, architecture changes, threshold changes, or unrelated ADR modifications were made.
G5 remains NOT RUN. G4 remains FAIL. All 16 ambitions remain committed.