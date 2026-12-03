# G5 Reference Inventory Reconciliation — 174,098 vs 8,545

**Status:** **RESOLVED (both figures recomputed from source) · REFERENCE MANIFEST PRODUCED (1,019 sequences / 174,098 frames) · NOTHING ACQUIRED · H-1 NOT EXECUTED — CUSTODIAN UNNAMED**
**Date:** 2026-11-29
**Artifacts:** `G5_REFERENCE_FRAME_INVENTORY.json` (new), this note
**Scope:** metadata only. No image was downloaded, no audit run, no seal, no archive, no threshold or estimator change.

---

## 1. The two numbers, and what each one is

| Figure | Meaning | Source | Verified |
|---|---|---|---|
| **174,098** | every **annotated frame** of all 1,019 historically exposed sequences, across all splits | upstream CO3D metadata: `research/stage1d_m1_approval_capacity_v1/co3d_exact_sequence_inventory.csv` column `total_frame_annotations` | **exact** (Σ over the 1,019 = 174,098) |
| **8,545** | the ledger's claim for the **local pixel exposure**: union of the frames acquired in Stage 1B, 1C and 1D | `G5_HOLDOUT_EXPOSURE_LEDGER.json` `union_frame_count` | **does not reproduce**; recomputation gives **8,000** (see §3) |
| **8,000** | actual unique `(sequence, frame)` keys in the three acquisition manifests (767 + 3,866 + 4,000 − 633 shared) | `STAGE1B_ACQUISITION_MANIFEST.json`, `stage1c_acquisition_v1/acquired_image_manifest.csv`, `stage1d_m2_expanded_pilot_execution_v1/pilot_image_manifest.csv` | **exact**, and every key is present in the 174,098 manifest |
| **2,040** | annotated frames of the 316 reserved candidate sequences (min 3, max 12 per sequence) | same upstream CSV | **exact** (Σ = 2,040) |

They are not rival estimates of one quantity. 174,098 is the **annotation-level** population of the exposed
sequences; 8,000/8,545 is the **pixel-level** subset that was actually downloaded and used. Local
acquisition touched 8,000 of 174,098 frames — **4.6 %**. Every exposed sequence was touched; none was
touched in full.

## 2. Why the audit's reference set is 174,098, not 8,000

The H-2 specification is frozen on "every annotated frame of all 1,019 exposed sequences (174,098)".
That is the correct target for a pixel-level duplicate audit: a candidate capture is a raw photograph,
and a near-duplicate can exist in any frame of an exposed object's capture, not only in the frames that
happened to reach a training loop. Restricting the reference set to the 8,000 locally used frames would
silently reduce audit recall against frames of an exposed object that were never downloaded — and the
frozen fail-closed rule ("a missing reference frame aborts, because a candidate's exclusion cannot be
ruled out") exists precisely to prevent that substitution.

The 8,000 figure is still the right measure of *what the model saw*. It belongs in the exposure record,
not in the audit's reference coverage.

## 3. The 8,545 figure is overstated by 545 — separately from the 174,098 question

Recomputing the ledger's own arithmetic from its three evidence manifests:

```
Stage 1B        767 unique keys
Stage 1C      3,866 unique keys   (3,714 acquired + 152 rejected_constant_frame)
Stage 1D      4,000 unique keys
shared 1B∩1C    632 keys
shared 1B∩1D      1 key
────────────────────────────
union         8,000 unique (sequence, frame) keys
```

The ledger computed `767 + 3,866 + 4,000 − 88 = 8,545`, i.e. it assumed only 87 Stage 1B/1C frames were
shared. The manifests show **632**. Worked example — sequence `110_13048_23163`:

| Stage 1B frame | Stage 1C frame | Same file |
|---|---|---|
| `frame000001.jpg` | `frame000001.jpg` | yes |
| `frame000006.jpg` | `frame000006.jpg` | yes |
| `frame000013.jpg` | `frame000013.jpg` | yes |
| `frame000018.jpg` | `frame000018.jpg` | yes |
| `frame000183.jpg` | `frame000183.jpg` | yes |
| `frame000188.jpg` | `frame000188.jpg` | yes |
| `frame000195.jpg` | `frame000195.jpg` | yes |
| `frame000200.jpg` | `frame000200.jpg` | yes |

The 79 overlapping Stage 1B/1C sequences share most of their selected frames, not 87 frames in total.
The ledger's `union_frame_count: 8,545` is therefore **wrong by +545**.

**Consequence:** the headline "1,019 sequences / 8,545 frames" in `G5_HOLDOUT_EXPOSURE_AUDIT.md` §1 and
§3.3 overstates local exposure volume. It does **not** affect any gate: the exposure *rule* (any touched
sequence is exposed) is unchanged, sequence membership is unchanged (1,019), and H-2/H-3/H-4 bind to the
174,098-frame reference manifest, not to 8,545. The correction is recorded here and is **not** applied to
the signed ledger or the audit document — that needs owner sign-off, since both are signed records.

## 4. The authoritative reference manifest

`RHAN-ATLAS/14_VALIDATION/G5_REFERENCE_FRAME_INVENTORY.json`
**root_sha256 `c871c3a726f6c05db6c69c977be62ca6eaee09e82e70356c1feef0a966c7603c`**
file sha256 `3a6ecc85a424cac5449cd29d725fd68b401a25fa192f5116b502a07448043c13` (3.3 MB)

| Category | Sequences | Annotated frames |
|---|---:|---:|
| apple | 109 | 16,387 |
| banana | 100 | 17,854 |
| bottle | 110 | 17,186 |
| bowl | 100 | 18,022 |
| cake | 100 | 17,770 |
| cup | 100 | 17,605 |
| donut | 100 | 17,578 |
| orange | 100 | 16,388 |
| sandwich | 100 | 17,296 |
| vase | 100 | 18,012 |
| **Total** | **1,019** | **174,098** |

Contents: `reference` maps each sequence to its exact `frameNNNNNN` ids; `reference_meta` adds category,
annotation count and source archive per sequence; `provenance` records the SHA-256 of the exposure
ledger, the exposure classification, the upstream inventory CSV and **all 30 central-directory indexes**,
plus per-file SHA-256 for the 12 frames sourced from local Stage 1B bytes.

### How it was produced (no image reads)

1. Enumerate `frameNNNNNN.jpg` members from the 30 CO3D central-directory indexes
   (`research/stage1c_acquisition_v1/cd_*.json`) → 174,086 frames over **1,017** sequences.
2. Two exposed apple sequences (`360_37846_72423`, `442_63298_125111`) are absent from those indexes;
   their annotated counts are 8 and 4, and the local Stage 1B bytes contain exactly 8 and 4 frames,
   whose SHA-256 is recorded in the manifest. 174,086 + 12 = **174,098**.
3. Assert, per sequence, that the enumerated frame count equals `total_frame_annotations` **and**
   `valid_candidate_frames` from the upstream CSV — 1,019/1,019 agree, 0 mismatches.

### Independent cross-checks

- The CD listing equals `total_frame_annotations` for **all 5,064 indexed sequences** (0 mismatches),
  so the index is a faithful frame inventory, not a sample.
- All 8,000 locally used keys are present in the manifest (subset check: 0 missing).
- The manifest loads through `scripts/download_holdout.py::_load_frame_inventory` as 1,019 sequences /
  174,098 frames, and its content root recomputes.

## 5. What this means for acquisition

| Item | Number |
|---|---|
| Reference frames to acquire | 174,098 (~14.6 GB at the measured 84 KB/frame) |
| Candidate frames to acquire | 2,040 (~0.17 GB) |
| Total images / bytes | 176,138 / ~14.8 GB |
| Reference sequences whose archive is resolved | 1,017 (30 indexed archives) |
| Reference frames already present locally (Stage 1B bytes) | 12 |
| Candidate sequences already locatable in the indexed archives | 147 (966 frames) |
| Candidate sequences whose archive is **not** yet known | **169** (1,074 frames) |
| Candidate-side archive mapping in the upstream CSV | **none** (`not_resolved_metadata_only` for all 316) |
| Category archives in scope | 56 (829.8 GB total), **30 indexed**, **26 not indexed** (254.0 GB) |
| Central directories still to fetch | ~164.6 MB of range reads — enough to locate the 169 candidates |

So the candidate-side archive mapping is not a data conflict; it was never materialised (the upstream
inventory was metadata-only for that partition). It is recoverable cheaply: fetch the 26 remaining
central directories (~165 MB), locate the 169 sequences and their 1,074 frames, then range-extract.

The 12 local reference frames are the only reference bytes already on disk; all other reference frames
must be extracted from the archives. `download_holdout.py` reads only local indexes, so the 26 central
directories must exist before it can serve the missing sequences — it fails closed on them today.

## 6. Order of operations from here

1. Name the custodian (owner action) → record in `G5_CUSTODY_IDENTITY.json`.
2. Custodian executes H-1 (`build_reservation_draft.py --mode execute`) → `G5_HOLDOUT_RESERVATION.json`.
3. Fetch the 26 missing central directories under custodian control (metadata, ~165 MB).
4. Range-extract 176,138 frames; verify per-frame SHA-256, decode and exact inventory coverage.
5. H-2a control validation (Stage C against the two known same-object pairs), then H-2, H-3, H-4.

## 7. Not done (explicitly)

No image acquired; no reservation executed; no audit, seal or archive; no custody receipt; no training,
calibration or holdout access; no threshold, estimator or margin change; no commit. The 8,545 correction
in §3 is reported, not applied.
