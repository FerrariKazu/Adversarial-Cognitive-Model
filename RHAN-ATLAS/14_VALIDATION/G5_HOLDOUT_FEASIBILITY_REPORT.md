# G5 Confirmatory Holdout — Feasibility Report

**Status:** **FEASIBILITY ONLY — HOLDOUT NOT RESERVED · NOT SEALED · NOT ELIGIBLE** ·
**D-14 AMENDMENT PROPOSED (not approved)** · **H-0 NOT FROZEN** · **THRESHOLDS NOT FROZEN** ·
**R-04 RECLASSIFIED (custody controls listed separately)** ·
**NO CUSTODIAN** · **NO DATA ACQUIRED** · **LABELS NOT OPENED** · **G5 NOT RUN** ·
**G4 FAIL (unchanged)** · **U-01 OPEN** · **Wave 4 BLOCKED** · **ADR-016 PROPOSED**
**Date:** 2026-11-28
**Question:** can the available CO3D v2 test population support the approved
category-balanced confirmatory evaluation, at what frame floor, and what is missing if not?
**Companions:** `G5_HOLDOUT_RESERVATION_DRAFT.md` (H-0 rule and pool),
`G5_NEAR_DUPLICATE_AUDIT_SPEC.md` (H-2 procedure),
`G5_D14_SOURCE_INDEPENDENCE_ASSESSMENT.md` (D-14, unamended).

---

## 1. Authoritative metadata reconciliation — resolved

**Source.** CO3D v2 `co3dv2_231130`, annotation shards `<category>_000.zip` (acquired
2026-11-24; members hashed in the pool artifact). The authoritative test partition is the
`test` key of `set_lists/set_lists_fewview_test.json`.

**Cause.** The inventory's `split_proxy` column counts any `*_test*` set list. Each category
also ships `set_lists_manyview_test_0.json`, a single-sequence many-view list whose sequence
appears under that file's `train`, `val` and `test` keys and in no few-view split. That is
the constant +1: ten sequences, ten categories.

| | Authoritative few-view test | Local `split_proxy` | Difference |
|---|---:|---:|---:|
| Test sequences | **436** | 446 | +10, one per category |
| Exposed in test | 120 | 120 | 0 |
| Free | **316** | 326 | +10 |

Per-category set differences are exactly `{proxy} \ {authoritative} = {one ID}`, listed in
§2 of the reservation draft and in the artifact, with `missing_from_proxy = ∅` in every
category. The ten proxy-only IDs are `540_79043_153212`, `610_96665_193716`,
`618_100690_201667`, `602_93517_186985`, `472_66839_131490`, `575_84340_166477`,
`492_70706_137521`, `592_89298_179294`, `432_61184_119599`, `501_72100_140329`.

**Verification against the exposure ledger.** All 120 exposed test sequences are in the
authoritative partition (apple 20, bottle 20, the other eight 10 each), so the correction
changes free capacity and nothing about exposure. None of the ten proxy-only sequences is
exposed. D-14's 436/120/316 is therefore confirmed by recomputation, not merely accepted.

**Consequence for the pool.** H-0 now reads the authoritative partition. The earlier
446-based figures (326 / 204 / 134 free) are superseded: the free pool is **316**, with
**194** at six frames and **124** at eight. The ten many-view sequences are held as a
documented, named reserve — they are the only ~100-frame sequences in the test population,
so admitting them would raise every frame count below. Using them is a protocol-mixing
decision for the owner, not a capacity discovery.

## 2. Per-category eligibility analysis

Metadata only: `valid_candidate_frames` (annotated frames, verified equal to the length of
the protocol's frame list for all 316 free sequences), `mask_annotated_frames` (equal to the
same number for all 316), viewpoint quality present, point-cloud quality absent.

| Category | free | ≥3 | ≥4 | ≥5 | ≥6 | ≥8 | ≥10 | ≥12 | frames | median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| apple | 30 | 30 | 25 | 19 | 15 | 9 | 1 | 0 | 174 | 6 |
| banana | 40 | 40 | 37 | 30 | 24 | 13 | 2 | 0 | 248 | 6 |
| bottle | 30 | 30 | 27 | 24 | 21 | 16 | 6 | 0 | 212 | 8 |
| bowl | 10 | 10 | 10 | 10 | 9 | 4 | 3 | 1 | 78 | 7 |
| cake | 38 | 38 | 32 | 28 | 24 | 14 | 5 | 0 | 245 | 7 |
| cup | 40 | 40 | 33 | 27 | 22 | 15 | 3 | 0 | 244 | 6 |
| donut | 18 | 18 | 16 | 11 | 10 | 7 | 3 | 0 | 117 | 7 |
| orange | 40 | 40 | 36 | 28 | 23 | 17 | 5 | 0 | 259 | 7 |
| sandwich | 30 | 30 | 27 | 23 | 22 | 13 | 4 | 0 | 204 | 6 |
| vase | 40 | 40 | 35 | 29 | 24 | 16 | 5 | 0 | 259 | 6 |
| **total** | **316** | **316** | **278** | **229** | **194** | **124** | **37** | **1** | **2,040** | **6** |

Data completeness, assessed from metadata only:

- **Annotation availability.** Every free sequence has 3–12 annotated frames; the mask path
  is present for every one of them. No sequence has zero frames, and none needed the
  unknown-split or quarantined path.
- **Temporal coverage is sparse by protocol design.** The annotated frames span a median of
  153 capture frames with a median of 145 unlisted frames between samples — the few-view
  test list is a sparse sample of each capture, not a contiguous clip. A "3-frame sequence"
  is therefore three sampled views of a long capture, not a 3-frame video.
- **Why the counts stop at 12.** CO3D's few-view test protocol lists a small number of frames
  per test sequence. The frame count is annotation density, not image quality: the images at
  every listed frame exist, and the same sequence's remaining frames are simply not in the
  test list.
- **Not assessed here.** Decode success, box quality, occlusion and object visibility are
  image/label properties. None was read, so none is claimed.

## 3. Minimum-frame options and recommendation

| Option | Free | Bowl | Donut | Balanced n ≤ | What the floor means |
|---|---:|---:|---:|---:|---|
| **A. ≥ 3 — the protocol's own list** | 316 | 10 | 18 | 10 | every sequence the authoritative test partition defines |
| B. ≥ 4 | 278 | 10 | 16 | 10 | drops 38 sequences with three annotated views |
| C. ≥ 5 | 229 | 10 | 11 | 10 | drops a further 49; no protocol basis |
| D. ≥ 6 — role-construction floor | 194 | **9** | 10 | 9 | the project's evidence-construction minimum, not an AP50 rule |
| E. ≥ 8 — strict sensitivity | 124 | **4** | 7 | 4 | selects the densest captures only |
| F. ≥ 10 | 37 | 3 | 3 | 3 | 12% of the pool; one category has one sequence |

**Recommendation: option A, with option D reported as a pre-registered sensitivity
analysis.** This recommendation is now carried as proposed owner decision OD-D14-1/OD-D14-2 in
`G5_D14_DESIGN_AMENDMENT.md`; it remains unapproved and unfrozen here. Grounds, in order of weight:

1. The few-view test list *is* the authoritative definition of the evaluation unit. Its
   length is the protocol's frame budget, so a floor above 3 removes protocol-conforming
   sequences for having few annotated views, not for being invalid.
2. Per-sequence AP50 is defined over whatever frames the sequence lists. Adding a frame
   floor does not make the estimator more valid; it changes the population, and the change is
   not neutral — it systematically favours densely annotated captures, which correlate with
   capture style and object presentation.
3. Options D–F were inherited from *role construction* (2 complementary + 1 duplicate + 1
   near-duplicate + 1 foreign + 3 additional frames), which is a requirement of the synthetic
   evidence-construction protocol, not of confirmatory AP50. Reusing it as an evaluation
   floor conflates two different needs. Reporting D as a sensitivity analysis preserves the
   comparison without letting it redefine the estimand.
4. Options B and C have no derivation at all: they are neither protocol-defined nor
   requirement-derived, and they would remove real capacity on an arbitrary basis.

**What the recommendation does not do.** It does not make D-14 viable. Bowl holds exactly
ten free sequences at floors 3–5, so the design has zero margin before the audit, and D is
already below ten. The recommendation is not "choose 3 because bowl then reaches ten" —
bowl reaches ten at 3, 4 and 5 equally, and no floor gives it margin. The honest reading is
that the frame floor is not the binding constraint; **bowl's total capacity is**.

If the owner prefers D, the consequence is immediate and stated: the ten-category balanced
design cannot have n = 10, and D-14's reopen clause fires before the audit even reports.

## 4. Near-duplicate audit preparation

Fully specified in `G5_NEAR_DUPLICATE_AUDIT_SPEC.md`; the operative facts:

- **Scale:** 2,040 candidate frames against 174,098 reference frames from all 1,019 exposed
  sequences (763 train, 136 dev, 120 test). 176,138 images, ≈ 17 GB.
- **Stages:** DCT pHash (64-bit, 4 × 16-bit band blocking, Hamming ≤ 4 confirm / 5–8 review) →
  DINOv2 ViT-B/14 CLS cosine (≥ 0.95 confirm / 0.90–0.95 review) → ORB + RANSAC geometric
  verification inside the review band only.
- **Rule:** any flagged frame excludes the whole candidate sequence; exclusions are closed
  transitively over the match graph; nothing is ever added, substituted or re-ranked.
- **Record:** content-addressed `G5_NEAR_DUPLICATE_AUDIT.json` with per-pair evidence, image
  hashes, threshold-record hash, coverage counts and custodian attestation; `clean`/`excluded`
  verdicts only, never `eligible`.
- **Thresholds are provisional** and are frozen by an owner record only after the rule is
  calibrated on the two known same-object pairs (positive control) and cross-category pairs
  (negative control). No holdout verdict exists before that freeze.
- **Blocked on:** images (R-04 + custodian) and DINOv2 ViT-B/14 weights (absent locally).

## 5. Holdout capacity and feasibility

| Floor | Nominal pool | Balanced design ceiling (total) | D-14 ten-per-category | Achievable after a non-empty audit |
|---|---:|---:|---|---|
| A ≥ 3 | 316 | 100 | met by metadata only | **no** — bowl 10, any exclusion fails |
| B ≥ 4 | 278 | 100 | met by metadata only | no |
| C ≥ 5 | 229 | 100 | met by metadata only | no |
| D ≥ 6 | 194 | 90 | **not met** (bowl 9) | no |
| E ≥ 8 | 124 | 40 | not met | no |
| F ≥ 10 | 37 | 30 | not met | no |

- **D-14's stated target (n = 100–200, 10–20 per category) is not attainable.** The upper
  half needs 20 per category; bowl's entire free population is 10. Even the lower bound of
  n = 100 requires n = 10 in every category, which only the loosest floors allow, and only
  before the audit removes anything.
- **Expected audit effect is unquantified and one-sided.** Exclusions can only reduce the
  pool. The exposure ledger already contains two manually found same-object pairs among
  1,019 sequences; that is evidence the phenomenon exists, not a rate that can be projected.
  With bowl at exactly ten, the design's viability turns on bowl having **zero** duplicate
  collisions against 174,098 reference frames — a prior that must be measured, not assumed.
- **Nominal capacity is not verified eligibility.** The 316 is a metadata ceiling; every
  sequence remains `confirmatory_eligible: false`, unsealed, and unaudited.
- **Options if the owner wants a viable confirmatory design** (all are owner decisions and
  none is taken here):
  1. Reopen D-14 with fewer binding categories — dropping bowl makes donut (18) the new
     minimum and would permit n = 10 with room for exclusions, at the cost of changing S-02.
  2. Reduce n below ten per category — contradicts D-14's own minimum and weakens the
     category-balanced claim.
  3. Admit the ten `manyview_test_0` sequences — adds one per category, mixes CO3D
     protocols, and still leaves bowl at 11 with no margin for an audit hit.
  4. Move to uCO3D — requires D-11, a new ADR, its own licence record and its own duplicate
     audit; explicitly out of scope here.

None of these is a capacity tweak: each changes an approved estimand, the source dataset, or
the pre-registered thresholds. That is why the feasibility answer is a decision input, not a
plan.

## 6. H-0 reservation-rule status

`h0-category-stratified-canonical-id-v1` is implemented, tested (35 tests) and **drafted,
not frozen**:

- **Universe** now the authoritative few-view test partition (436), not `split_proxy` (446).
- **Frame floor E** is not chosen (§3 recommendation only), so the rule cannot be signed.
- **Order, whole-pool sealing, first-n subset, audit-removes-only, metadata-only** are
  written down and enforced in code (`select_evaluation_subset` refuses a short category
  rather than truncating).
- **Artifact:** `G5_HOLDOUT_POOL_DRAFT.json`, root `f6dd96af…4a8580`, status
  `DRAFT_UNRESERVED_UNSEALED`; verifier rejects any reservation, seal, or eligibility claim.
- **Not frozen because** the source discrepancy is now resolved but the floor, the
  `manyview_test_0` reserve question, and the D-14 amendment are all open. Freezing H-0
  before those would encode an undecided rule as if it were agreed.

## 7. Development data and model readiness

| Item | Status | Detail |
|---|---|---|
| DINOv2 ViT-B/14 weights | **ABSENT** | `checkpoints/dinov2_vits14_pretrain.zip` exists only as a 25-byte `Zone.Identifier` stub; no weights file, and the stub names ViT-S/14 anyway. Audit and feature extraction are both blocked |
| Development images | **PARTIAL** | 378 JPEGs across 50 banana sequences (`data/co3d/banana_images/`), the Stage 1B pilot. Ten categories are not present |
| Development masks | **ABSENT** | 0 mask files locally; CO3D ships masks in separate archives that were never downloaded. The 378 banana JPEGs are unlabelled for training |
| Frozen mask→box derivation | **IMPLEMENTED, NOT FROZEN** | `rhan_atlas/data/annotation_pipeline.py`: `BoxDerivationRule("mask-bbox-v1", mask_threshold=0.5)` and `derive_box`, tested; the module states the rule is not frozen until the owner records one, and it cannot run without masks |
| RHAN detection-head training inputs | **ABSENT** | `checkpoints/` holds stubs plus an intake manifest for files that are not on disk; `training_complete.json` names a checkpoint (`rhan_next_ais_hpc_best.pth`) that does not exist |
| Comparator definition and inputs | **NOT DEFINED** | S-05 makes comparator compatibility (same 64-candidate contract) an explicit prerequisite; no comparator model, weights or training inputs exist |
| Calibration fitting inputs | **ABSENT** | no candidate or comparator outputs on development sequences; D-10 not granted |
| Evaluator | **IMPLEMENTED, UNFROZEN** | `g5-eval-v2` conformance suite passes; evaluator manifest root `0657f33b…` is `UNFROZEN` while sources move |

**What can begin immediately, without touching the confirmatory holdout:**

1. Audit tooling: pHash and ORB stages can be built and unit-tested; the DINOv2 stage can be
   written against the documented interface. Negative controls can run on the 378 local
   banana frames today; the positive control needs the two known same-object pairs acquired.
2. Frame-floor decision and the D-14 amendment wording (§3), which gate everything else.
3. Mask/box acquisition and the owner's freeze of the mask→box rule — these do not require
   the holdout and are on the critical path for candidate and comparator training.
4. Sample-size machinery under S-09 Rule A, once dev variance exists.

**What cannot begin:** candidate or comparator training (no masks, no boxes, no weights), the
dev pilot (no trained models), calibration (no model outputs), and the audit verdicts (no
images, no embedding weights).

## 8. Exact remaining prerequisites for G5, in order

| # | Prerequisite | Owner / gate | State |
|---|---|---|---|
| 1 | Frame floor E chosen; D-14 amended or reopened — **proposed text in `G5_D14_DESIGN_AMENDMENT.md` (OD-D14-1/OD-D14-2)** | owner | **OPEN (proposed)** |
| 2 | `manyview_test_0` reserve: use or exclude, recorded — **proposed exclusion (OD-D14-3)** | owner | **OPEN (proposed)** |
| 3 | H-0 frozen | owner + amendment | **OPEN** (rule drafted) |
| 4 | Custodian named; custody/integrity controls specified (sealing protocol, append-only access ledger, one-shot opening rule, quarantine checks) — R-04's institutional-authorization aspect is covered by the professor permission and is **not** an administrative blocker (`G5_D14_DESIGN_AMENDMENT.md` §D.1) | custodian | **OPEN (custodian not named)** |
| 5 | H-1 reserve by canonical ID (316 / floor-E pool) | custodian | **BLOCKED** |
| 6 | Images acquired for 176,138 frames; DINOv2 ViT-B/14 weights acquired | custodian + storage | **BLOCKED** |
| 7 | Threshold record frozen; audit calibrated on known pairs | owner (H-2a) | **OPEN** |
| 8 | H-2 audit run; surviving counts reported | custodian | **BLOCKED** |
| 9 | H-3 seal + H-4 custody receipt | custodian | **BLOCKED** |
| 10 | Dev masks + boxes acquired; mask→box rule frozen | owner | **OPEN** |
| 11 | Candidate trained and frozen (H-5); comparator trained and frozen (S-05) | — | **BLOCKED** |
| 12 | Dev pilot → n (H-6); preregistration frozen with evaluator, test-suite, dependency and frame-manifest hashes (H-7) | — | **BLOCKED** |
| 13 | G5 execution authorization (H-8/H-9) | owner | **BLOCKED** |
| 14 | G4 gate — blocks *claiming* a G5 PASS, not G5 execution (G5 can execute independently; cumulative acceptance cannot pass while G4 remains FAIL) | gate | **FAIL (measured)** |

## 9. Boundaries observed

No G5 execution; no holdout reserved, sealed or opened; no confirmatory label or mask read;
no model trained; no calibration fitted; no threshold, estimand, owner decision or gate status
changed; no uCO3D introduced; no acquisition; no institutional request filed; no Git commit.
Counts above are nominal metadata capacity and are labelled as such throughout.
