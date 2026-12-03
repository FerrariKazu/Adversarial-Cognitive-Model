# G5 Execution Readiness Report

**Status:** EXECUTION PREPARATION — **G5 NOT RUN** · **HOLDOUT NOT RESERVED, AUDITED, SEALED OR OPENED** ·
**NOTHING FROZEN** · **NO COMMIT MADE**
**Date:** 2026-11-29
**Scope:** work completed after the owner approved the D-14 direction (3-frame primary floor,
6-frame sensitivity, exclude many-view, keep all ten categories, allow justified unequal
allocation, stop if power is insufficient).

This report records what is executable now, what was actually executed on development data,
and what still waits on owner decisions or a named custodian. It is not a new plan.

---

## 1. Verified technical corrections

| Correction | Verification |
|---|---|
| 63-bit pHash | `rhan_atlas/audit/near_duplicate.py`: `PHASH_BITS=63`, 9 × 7 bands. `test_phash_is_63_bits_not_64` passes. |
| Nine-band blocking recall ≤ 8 | Pigeonhole: 8 flips across 9 bands must leave one band untouched. Adversarial tests distribute flips across every band and confirm recall at ≤ 8; distance 9 is not guaranteed. `tests/test_rhan_atlas_g5_near_duplicate_blocking.py` (22 tests) passes. |
| Confirm / review / clear and stage C | Confirm ≤ 4 flags unconditionally; review 5–8 routes to stage C and does not auto-exclude; clear ≥ 9. `flagged()` implements this and is covered by the blocking tests. |
| No silent pair drops | Blocking is a recall filter only; exact Hamming distance is recomputed on every survivor. The audit runner asserts that every ≤ 8 pair survived blocking. |
| Bootstrap power is the actual gate | `rhan_atlas/evaluation/power_simulation.py` uses the S-02 category-balanced estimator and the S-09 paired category-stratified bootstrap (not only the normal approximation). DE fixed at 1.0. |
| Type-I at the +0.10 boundary | 0.058, Wilson 95% CI [0.045, 0.074], 1,000 datasets × 400 resamples, σ=0.30, unequal n. Nominal 5% is inside the MC interval. |
| Power scenarios | See §2. These are simulation assumptions, **not pilot results**. |
| Category minimum | n=1 yields one replicate value and zero variance (no uncertainty estimate); n=2 retains few distinct replicates; n≥3 is the defensible floor, n≥4 comfortable. The bootstrap support curve is in `G5_D14_POWER_SIMULATION_RESULTS.md`. |
| H-0 random ranking | `select_evaluation_subset_random` is deterministic SHA-256(salt|seed|category|id), category-stratified, order-independent, refuses short categories. Seed is a recorded protocol parameter, not yet frozen; it is not derived from model outcomes. The whole surviving pool remains the sealed object. |

**Power with the actual pool capacities (σ=0.30, 500 datasets × 300 resamples):**

| Design | +0.12 | +0.15 | +0.20 |
|---|---:|---:|---:|
| 3-frame pool (n=316) | 0.300 [0.261, 0.342] | 0.874 [0.842, 0.900] | 1.000 |
| 6-frame pool (n=194) | 0.240 [0.205, 0.279] | 0.724 [0.683, 0.761] | 1.000 |

If the frozen alternative is +0.12 at σ=0.30, the stop rule (OD-D14-6) applies: the design does
not reach 0.80 and must report the achievable MDE or seek a separately authorised source. At
+0.15 the 3-frame design reaches 0.80; the 6-frame sensitivity does not.

---

## 2. Development-data inventory and acquisition

- Source population: 1,019 `DEVELOPMENT_EXPLORATORY` sequences from
  `G5_SEQUENCE_EXPOSURE_CLASSIFICATION.json`.
- Quarantine applied: `120_14058_28338` (orange) and `12_104_640` (apple) removed.
- Used: **1,017** sequences across all ten categories; 3-frame floor **1,017**, 6-frame floor **976**.
- Proposed sequence-disjoint split (deterministic SHA-256, salt `g5-dev-split-v1`):
  **train 692 / calibration 171 / pilot 154**. The builder asserts pairwise disjointness.
- Artifact: `RHAN-ATLAS/14_VALIDATION/G5_DEVELOPMENT_INVENTORY_DRAFT.json`
  (`root_sha256 cbe8dd249d31bdfe2fdd7e240430d64861442f4b204c0f317531566423157443`).
- Builder: `scripts/build_g5_development_inventory.py`.

### Storage (measured basis, not a transfer receipt)

Compressed mask sizes were read from real CO3D central directories already on disk, then applied
to the inventory frame counts. Estimated mask storage: **2.109 GiB**; recommended acquisition
budget **6 GiB** (PNG variance + retries). Artifact:
`RHAN-ATLAS/14_VALIDATION/G5_DEVELOPMENT_STORAGE_ESTIMATE.json`; builder:
`scripts/g5_development_storage_estimate.py`.

### Actual development acquisition performed

- Fetched **202 native CO3D banana masks** for sequence `41_1925_5792` (archive `banana_001.zip`)
  by HTTP range request, with size + CRC32 validation: **4,065,098 bytes**.
- Batch provenance: `data/g5_development/masks/banana/41_1925_5792/batch_manifest.json`
  (`provenance: native_co3d_mask`, per-frame SHA-256).
- Fetcher: `scripts/g5_fetch_development_masks.py`.

### Mask → box validation

On those 202 real masks: 202 boxes derived, 0 empty masks; pixel boxes are xyxy half-open and
within bounds; normalized xyxy also emitted. Adversarial checks: disconnected regions produce one
union box; a 1-pixel mask is rejected by `min_area_px`; NaN / out-of-range / non-2-D masks raise.
Derived boxes carry `provenance: derived` and a rule hash, distinct from native annotation
provenance.

- Validation artifact: `RHAN-ATLAS/14_VALIDATION/G5_MASK_PIPELINE_VALIDATION.json`.
- Annotation manifest: `RHAN-ATLAS/14_VALIDATION/G5_DEV_ANNOTATION_MANIFEST_banana_41_1925_5792.json`
  (202 records, 1 sequence, root `8a28eaca3479c48e4d8352bfba1aa6a2357a75e116f5af73cfbc668a75993103`).
- Validation runner: `scripts/g5_validate_mask_pipeline.py`.

The box rule remains a candidate (`frozen=False`) and is not frozen by this work.

---

## 3. DINOv2 ViT-B/14 artifact

- File: `checkpoints/dinov2_vitb14_pretrain.pth`
- Source: `https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth`
- Size: 346,378,731 bytes
- SHA-256: `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`
- Identity verified from state dict: 768-dim, 12 blocks, patch 14, 175 tensors → ViT-B/14, not the
  ViT-S stub.
- Licence: Apache 2.0 (DINOv2 LICENSE + MODEL_CARD).
- Provenance artifact: `RHAN-ATLAS/14_VALIDATION/G5_DINOV2_VITB14_PROVENANCE.json`.

---

## 4. RHAN and comparator readiness

**RHAN candidate**
- 64-query architecture exists: `VisualEncoder`, `QueryDecoder` (64 object queries + scene query),
  `TypedHeads`, and `rhan_atlas/inference/emission.py` with strict checkpoint loading and
  content-addressed raw artifacts.
- The emission path emits all 64 slots, applies no threshold/NMS, and re-derives candidates from
  the written artifact before returning them.
- **Missing for genuine trained-head output:** a trained, frozen detection-head checkpoint. The
  default/current state is `untrained`; status remains `A1_genuine_emission_unverified_training`.
  Training is blocked by D-10 and by the rule that training follows H-4 sealing.
- Authoritative objective: `L_det` = focal objectness + Gaussian box NLL + mask BCE/Dice
  (`RHAN-ATLAS/10_TRAINING/OBJECTIVES_AND_LOSSES.md`). Supervision: mask-derived boxes, category,
  frame identity. Checkpoint: strict `state_dict` for encoder + heads, SHA-256 recorded in the
  preregistration.

**Comparator (implemented)**
- `rhan_atlas/evaluation/prior_only.py`: deterministic, image-independent prior-only detector.
  Fixed 8×8 normalized grid, fixed prior score, category from the manifest; exactly 64 candidates
  per frame.
- Implementation SHA-256: `594efbd266f4d6e4877de9cd69f67d797d17efba79ebd015a8343beaa4c2a0ec`.
- Tests: `tests/test_rhan_atlas_g5_prior_only.py` (6 passed), including full S-05 contract
  acceptance and rejection of a 63-candidate frame.

---

## 5. Evaluator audit and freeze candidate

- G5-focused tests: **341 passed** across `tests/test_rhan_atlas_g5_*.py`,
  `test_rhan_atlas_holdout.py`, `test_rhan_atlas_holdout_readiness.py`,
  `test_rhan_atlas_annotation_pipeline.py`.
- Evaluator manifest verifies: **29 entries**, root
  `0657f33b4577294db8aa9be0a5b084f5b6c0f9f39e46501f4b317ed019406689`, status `UNFROZEN`.
- Covered: S-01 all-point AP; S-02 category-balanced paired AP50; S-03 empty/GT-free handling;
  S-04 confidence-group matching with canonical tie-break; S-05 64-candidate contract; S-06
  fail-closed; S-07/S-08 calibration and Brier; S-09 bootstrap; S-10 power inputs; S-11 frame
  manifest/referential integrity.
- Remaining defect/limitation: `frame_manifest_sha256` is null because no holdout exists. This is a
  real blocker to freeze, not a code defect.
- Freeze candidate: `RHAN-ATLAS/14_VALIDATION/G5_EVALUATOR_FREEZE_CANDIDATE.json`
  (`status: UNFROZEN_PENDING_OWNER`). It records group hashes, test hashes and the comparator hash.
  **Not claimed frozen.**

---

## 6. Holdout execution tooling (H-1 … H-4)

- H-0 pool is metadata-only and already excludes many-view: the universe is the `test` key of
  `set_lists_fewview_test.json`; `manyview_test_0` is not admitted. Draft pools: 316 (any), 194
  (6-frame), 124 (8-frame).
- H-1 reservation: `build_reservation_draft` in `rhan_atlas/data/holdout_readiness.py`. Refuses
  without a named custodian, a granted `confirmatory_holdout` record, and a frozen preregistration
  hash. Returns `RESERVATION_CANDIDATE_NOT_SEALED`; does not reserve or seal.
- H-2 audit: `audit_phash_sequences` over precomputed hashes. Confirmed hits exclude; review-band
  hits return `review_required_stage_c` and do not exclude. Only removals are decisions.
- H-3 sealing: `seal_holdout` already exists and refuses on exposure overlap or missing
  authorization.
- H-4 custody receipt: `build_custody_receipt` binds seal hash, category counts and audit outcome;
  refuses a non-clear audit when `require_clear=True`.
- Quarantine: the pool builder consumes `G5_QUARANTINE_REGISTRY.json`; both entries are excluded.
- Tests: `tests/test_rhan_atlas_holdout_readiness.py` (4 passed).

**None of H-1…H-4 was executed on a real holdout.** No ID was reserved, no image acquired, no
audit run, nothing sealed or opened.

---

## 7. Remaining owner decisions and blockers

| Item | State | Blocks |
|---|---|---|
| Named custodian | **ABSENT** | H-1 reservation, H-3 sealing, H-4 receipt |
| D-10 (head training / calibration) | **PENDING** | training, pilot, candidate checkpoint |
| Frozen preregistration SHA-256 | **ABSENT** | reservation and sealing preconditions |
| H-0 rule freeze (canonical vs random-ranked) | **PROPOSED, NOT FROZEN** | reservation reproducibility |
| H-2a threshold freeze | **PROVISIONAL** | audit verdicts |
| Evaluator freeze | **CANDIDATE ONLY** | preregistration |
| Frame floor formal record | **APPROVED DIRECTION, NOT TRANSCRIBED** | preregistration |
| Comparator as primary | **IMPLEMENTED** | preregistration must name its hash |
| D-11 / uCO3D | **CONDITIONAL; NOT A BLOCKER** | fallback only |

---

## 8. Executable now vs must wait

**Executable now (development only):**
- Acquire more development masks within the 6 GiB budget, one category at a time.
- Build the development supervision manifest and sequence-disjoint splits.
- Extract DINOv2 ViT-B/14 development features.
- Run the prior-only comparator and the evaluator contract on development fixtures.
- Re-run all conformance tests and re-verify the evaluator manifest.
- Compute H-0 pool candidates and H-2 hash-only audits on synthetic fixtures.

**Must wait:**
- Any model training or calibration (D-10 + H-4 sealing).
- Reserving holdout IDs (custodian).
- Running the real H-2 audit on holdout images (custodian + reservation).
- Sealing the holdout, issuing H-4, or opening it.
- Freezing H-0, H-2a, the evaluator or the preregistration.
- Any G5 confirmatory execution or PASS claim.

**Honesty note:** the holdout remains unconstructed and unopened; all numbers above are
development, simulation, or conformance results. G5 is not run.
