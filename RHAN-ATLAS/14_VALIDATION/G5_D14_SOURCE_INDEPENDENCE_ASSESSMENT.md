# D-14 — Confirmatory Source Independence Assessment

**Status:** **RECOMMENDATION ONLY — D-14 NOT APPROVED** · **NO ACQUISITION** · **HOLDOUT NOT
CONSTRUCTED** · **LABELS NOT OPENED** · **G5 NOT RUN** · **G4 FAIL (unchanged)** · **U-01 OPEN** ·
**Wave 4 BLOCKED** · **ADR-016 PROPOSED**
**Date:** 2026-11-27
**Question:** with every local CO3D sequence now classified DESIGN/EXPLORATORY, what can serve as an
independent confirmatory holdout, and what must be true before model training starts?

**Recommendation:** **primary — fresh upstream CO3D v2 sequences from the official test split that
are not among the 1,019 exposed sequences**, reserved by ID and sealed before any G5 training.
**Fallback — uCO3D**, but only under D-11, a new ADR, a licence record and its own cross-dataset
duplicate audit. **No local sequence is confirmatory-eligible.**

---

## 1. Why nothing local qualifies

`G5_SEQUENCE_EXPOSURE_CLASSIFICATION.json` (root `27952056…`) classifies all **1,019** exposed
sequences as `DEVELOPMENT_EXPLORATORY` with 0 confirmatory-eligible. They were used for feature
extraction (Stage 1B), checkpoint training/selection/locked test (Stage 1C), or diagnostic inference
(Stage 1D). Two are quarantined outright. The classification is not a judgement about quality; it is
a statement that development outcomes have already touched them.

Two consequences follow that the earlier D-14 discussion did not carry:

1. **Sequence-disjoint is not object-disjoint.** CO3D has no object identity. The apple pair
   (`12_108_643` / `12_104_640`) and the orange pair (`120_14053_27893` / `120_14058_28338`) are
   different sequences of the same physical object, downloaded separately. Any new sequence must be
   audited against the existing 1,019 at the image level; a new sequence ID proves nothing.
2. **A separate dataset release is not a separate observation process.** uCO3D is crowd-sourced
   turn-table video; CO3D v2 is also crowd-sourced. Same lab, overlapping category vocabulary. That
   raises the prior probability of shared physical objects, not lowers it.

## 2. Capacity of the primary source

The Stage 1C split manifest recorded upstream availability at acquisition time (no new metadata was
fetched for this assessment):

| Category | Upstream test | Exposed test | **Free test** | Free validation |
|---|---:|---:|---:|---:|
| apple | 50 | 20 | **30** | 40 |
| banana | 50 | 10 | **40** | 40 |
| bottle | 50 | 20 | **30** | 40 |
| bowl | 20 | 10 | **10** | 72 |
| cake | 48 | 10 | **38** | 38 |
| cup | 50 | 10 | **40** | 40 |
| donut | 28 | 10 | **18** | 18 |
| orange | 50 | 10 | **40** | 60 |
| sandwich | 40 | 10 | **30** | 30 |
| vase | 50 | 10 | **40** | 76 |
| **total** | **436** | **120** | **316** | **454** |

Where "exposed test" counts the 120 exposed sequences whose recorded split is the official test
partition (Stage 1B: 20 apple + 20 bottle; Stage 1C: 10 per category).

**Reading of the capacity:**

- 316 sequences is enough for a category-balanced design at n = 100–200 (10–20 per category), with
  bowl (10) and donut (18) as the binding categories.
- It is **not** enough for n = 300 at 10 categories, and any near-duplicate exclusion reduces the
  pool. If the audited pool falls below 10 per category, a 10-category category-balanced estimand
  cannot be powered from CO3D test sequences alone.
- The 454 free validation-split sequences are a secondary pool. They are untouched locally, but
  using upstream validation sequences for confirmation sits awkwardly with the convention that this
  split exists for model selection; it would need an explicit owner decision and a note in the
  preregistration. It is not recommended as the primary pool.

## 3. Candidate comparison

| Criterion | Fresh upstream CO3D v2 (test split) | uCO3D | New independent collection |
|---|---|---|---|
| Sequence overlap with the 1,019 | none by construction (different IDs) | **unknown**; no published disjointness from CO3D | none by construction |
| Object/near-duplicate overlap | must be audited (see §1) | must be audited; prior probability higher | none by construction |
| Annotation compatibility | same masks + poses as Stage 1C; same mask→box rule reusable | masks exist, but new format (mask video), new instance semantics | depends on own protocol |
| Licence | CC BY-NC 4.0, already reviewed for the programme | **CC BY 4.0** — different regime; needs its own record | own consent/ethics route |
| Domain compatibility | identical capture protocol, camera, categories | 1,070 LVIS categories ⊃ CO3D's 50; turn-table videos; different capture/lighting protocol | identical if same protocol |
| Split construction | official per-sequence split, already recorded locally | set lists exist; sequence-disjoint split must be constructed and documented | must be constructed |
| Storage | images + masks for ≤316 sequences, a few GB | corpus 19.27 TB (RGB 7.59, depth 9.69, GS 1.18); selective download of 10 categories is feasible but unquantified | small |
| Custodian | requires appointment + sealing | same | same |
| Time to sealed pool | shortest: metadata → IDs → audit → seal | weeks to months: ADR, ontology, licence, storage, audit | months |
| Verdict | **primary** | **fallback** | tertiary, out of scope for this programme |

### 3.1 uCO3D specifically

uCO3D is Meta AI's successor collection: ~170,000 crowd-sourced turn-table videos over the 1,070
LVIS categories, released under CC BY 4.0, with per-video segmentation masks, poses, depth and
Gaussian splats. It is **not** a superset of CO3D: it is a separate crawl.

That does not establish independence:

- CO3D's 50 categories are a subset of LVIS's 1,070, so category overlap is guaranteed.
- Both collections are crowd-sourced object scans. A contributor who scanned an object for one
  collection may have scanned the same object for the other, and neither release publishes an
  object-level identity that would let us check.
- Dataset identity is therefore **not** evidence of independent observations. Only an image-level
  near-duplicate audit against the 1,019 exposed sequences (plus the banana set, if admitted) can
  establish it, and even then only negatively — absence of a match, at a stated threshold.

Additional blockers before uCO3D could serve as primary: a new ADR (its licence is CC BY 4.0, not
the NC regime the programme's data-use record covers), an ontology mapping from 10 CO3D categories
to LVIS IDs, a storage budget for a selective download, and a new custodian arrangement.

### 3.2 Rejected options

- **Reusing the unused banana local sequences:** there are none. Banana is already in the 1,019
  (100 exposed sequences), and D-01 concerns *admitting* banana to development, not reserving it.
- **MVImgNet:** 238 categories, partial-view captures, access terms unresolved; a worse domain match
  than both candidates.
- **Synthetic or augmented data:** not observations; can never be confirmatory evidence.

## 4. Reservation and sealing protocol

The order matters more than the source choice. The failure mode to prevent is choosing holdout
sequences *after* seeing development results.

1. **Freeze the reservation rule (preregistration, before training).** Category-stratified,
   canonical-ID-ordered, deterministic: for each category, take the free test-split sequences in
   ascending sequence-ID order, audit them, and seal **the entire surviving pool**. No model output
   is consulted.
2. **R-04 granted**, custodian named, storage location and byte budget recorded.
3. **Reserve by ID from upstream metadata only** (no images, no masks, no labels). The reservation
   list, its hash, and the upstream set-list version are recorded.
4. **Near-duplicate audit, performed by the custodian.** For every candidate sequence, compute
   perceptual hashes and DINOv2 embeddings on its frames and compare against all 1,019 exposed
   sequences (plus banana if admitted) at the frozen thresholds used in Stage 1C. Only the verdict
   per sequence and the hash manifest leave the custodian. This step accesses holdout *images*; it
   does not access annotations and it cannot add sequences — it can only remove them. It is
   recorded as an access event.
5. **Seal** the surviving pool: content-addressed manifest, append-only access ledger, labels
   encrypted or held by the custodian. The evaluation set will be the first *n* sequences in the
   frozen canonical order, where *n* is fixed after the pilot and before opening.
6. **No development use.** The sealed pool is not used for training, calibration, model selection or
   feature inspection. Only the custodian reads it.
7. **One opening**, after the preregistration artifact is frozen, logged by the custodian, executed
   once. An infrastructure failure is a recorded deviation, not a silent re-run.

### 4.1 Decision point before training

If the audited, sealed pool has **fewer than 10 sequences in any category**, the CO3D primary path
cannot support a 10-category category-balanced estimand, and D-14 must be reopened with uCO3D as
the candidate — *before* training, not after a disappointing result.

If the pool has ≥10 per category but the pilot implies n larger than the pool, the same rule applies:
the estimand or the category set changes by decision, not by quietly dropping a category after
seeing its AP50.

## 5. What is required of the owner (D-14 restated)

The existing D-14 wording assumes a local source could be eligible. It should be amended to say:

> No locally acquired CO3D sequence is confirmatory-eligible. The confirmatory holdout is drawn from
> fresh upstream CO3D v2 test-split sequences not among the 1,019 exposed sequences, reserved by a
> frozen canonical rule and sealed by a named custodian before G5 training begins. uCO3D is
> authorised only as a fallback under a separate ADR and licence record, and only after its own
> near-duplicate audit against the full exposed set.

Pending that amendment, Stage 6 construction stays blocked, because the source is not yet
authorised at the design level.

> **Amendment proposed 2026-11-28 (DRAFT, NOT OWNER-APPROVED).**
> `G5_D14_DESIGN_AMENDMENT.md` supplies the full amended wording plus six proposed owner decisions:
> a primary ≥ 3-frame floor, a ≥ 6-frame pre-declared sensitivity population, exclusion of the ten
> `manyview_test_0` sequences as a documented reserve, retention of all ten categories, a reopened
> n requirement allowing unequal per-category counts constrained by capacity and a prospective
> power calculation, and an explicit stop condition. It also reclassifies R-04: the institutional-
> authorization aspect is covered by the professor permission, and the custody/integrity controls are
> tracked separately. Nothing there is approved, and §2's capacity table stands unchanged — bowl's
> 10 free sequences remain the binding constraint.

## 6. Not done in this assessment

No metadata was downloaded, no sequence reserved, no image or mask acquired, no audit run, no
custodian appointed, no label opened, no threshold changed. The capacity table is arithmetic on the
split manifest already in the repository.
