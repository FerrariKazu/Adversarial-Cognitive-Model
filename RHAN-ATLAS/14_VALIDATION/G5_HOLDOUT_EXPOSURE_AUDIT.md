# G5 Historical Exposure Audit and Holdout Sealing Record (Stage 6)

**Status:** EXPOSURE AUDIT **COMPLETE** · HOLDOUT **NOT CONSTRUCTED** · HOLDOUT **NOT OPENED** ·
**G5 NOT RUN** · **Date:** 2026-11-27
**Sequence-level ledger:** `14_VALIDATION/G5_HOLDOUT_EXPOSURE_LEDGER.json`
(file SHA-256 `3ededb057aa8ffae7523236e8b9ea0c2bd4079a5b1c1025c71e08a4ff65c43f8`;
content root `043c72fadaf1fa599744472772cc990b8ecc61bad81d8982e85bf79e6d3e7fad`)

**Headline:** every CO3D sequence this project has ever acquired is historically exposed — **1,019
distinct sequences across all 10 categories, 8,545 unique frames**. No local CO3D sequence can serve
as confirmatory evidence. A holdout must come from freshly acquired upstream sequences or another
authorized source (D-14), and no holdout has been constructed or opened.

---

## 1. What counts as exposure

A sequence is exposed if the project has used it for any of:

- checkpoint training or model selection (train/validation);
- test evaluation, at any point, including superseded evaluations;
- feature extraction, whether or not labels were used;
- exploratory or diagnostic inference, including inference with frozen checkpoints.

The rule is deliberately broader than "test set used". A sequence that shaped a checkpoint cannot
confirm that checkpoint, and a sequence whose features were computed has been seen by the
representation the evaluation depends on. Only sequences **never** touched may confirm.

Synthetic data (G4) and the pre-CO3D generations (CIFAR-12/STL-10 archives) do not consume CO3D
sequences and cannot contaminate a CO3D holdout; they are excluded from this ledger for that reason,
not because they are unimportant.

---

## 2. Partition-level audit

| Partition | Purpose | Sequences | Frames/images | Test subset |
|---|---|---:|---:|---|
| Stage 1B (`stage1b_evidence_integration_v1`) | DINOv2 feature extraction and evidence integration; train 60/480, validation 20/160, test 20/127 | 100 | 767 | 20 seq / 127 frames |
| Stage 1C (`stage1c_*`) | Checkpoint training (train 300/2,400), model selection (validation 99/792), locked final test evaluation (test 100) | 499 | 3,866 manifest members (3,714 accepted); 522 test images accessed | 100 seq / 522 images |
| Stage 1D pilot (`stage1d_m2_expanded_pilot_execution_v1`) | Feature extraction + frozen-model diagnostic inference; 8 clean views per sequence; 12,000 prediction rows | 500 | 4,000 | — (exploratory, not a test partition) |
| **Union** | — | **1,019** | **8,545 unique (sequence, frame) keys** | 120 seq / 649 frames (test-only) |

Arithmetic: 100 + 499 + 500 = 1,099 sequence slots; minus 79 Stage 1B/1C overlaps and 1
Stage 1B/pilot overlap = **1,019**. Frame slots 767 + 3,866 + 4,000 = 8,633; minus 87 shared
Stage 1B/1C frames and 1 shared Stage 1B/pilot frame = **8,545**. The ledger stores the exact
sequence identifiers and the frame count so the numbers are recomputable, not asserted.

Evidence: `STAGE1B_ACQUISITION_MANIFEST.json`, `final_acquisition_manifest.csv`,
`accessed_test_features.csv` + `authorization_receipt.md`, `pilot_image_manifest.csv`,
`pilot_model_inference_report.md`, `pilot_authorization_record.md`.

---

## 3. Findings

### 3.1 Every locally acquired sequence is exposed

The 499 Stage 1C sequences include 300 used to train the checkpoints and 99 used for model selection.
Those 399 sequences are exposed by definition even though they were never "test" data. The pilot's
500 sequences are disjoint from all 499 Stage 1C sequences (`s1c ∩ pilot = 0`), so the pilot did not
reuse Stage 1C source sequences as its authorization required; they are nevertheless exposed for
confirmatory purposes because features were extracted and predictions generated.

Consequence: **zero local CO3D sequences remain available for a confirmatory holdout.** This is
stronger than the earlier statement that only the test partitions were exposed.

### 3.2 The quarantined sequence was used in the pilot

Sequence `12_104_640` was quarantined during Stage 1C readiness for cross-partition near-duplication
(dHash 0 and 1 against train sequence `12_108_643`) and is absent from the Stage 1C manifest. It
appears in the Stage 1D pilot manifest with 8 frames and was used for diagnostic inference.

This is recorded, not repaired: the pilot is exploratory and its results are not G5 evidence, and no
historical artifact may be retroactively edited. But the quarantine decision was not propagated to
the pilot, and any future exclusion list must include this sequence explicitly rather than relying on
the Stage 1C manifest's absence.

### 3.3 Two earlier exposure figures in RHAN documentation are understatements

- "30 sequences, 185 frames" (ADR-016 D-10 and related text) counts only test partitions as they were
  understood at the time (apple/bottle 20 + 10 sequences). It understates test exposure, which is
  **120 sequences / 649 frames**, and omits training/validation exposure entirely.
- The narrower "120 sequences / 649 frames" figure is accurate only as **test-partition** exposure.
  Total exposure is **1,019 sequences / 8,545 frames**.

Neither correction changes G5's status; both change what a defensible holdout requires. ADR-016's
D-10 text should be amended when D-14 is recorded, not before (it is a proposed ADR).

### 3.4 Category coverage is complete

All ten categories (apple, banana, orange, cake, donut, sandwich, bottle, cup, bowl, vase) appear in
the exposed union. A holdout restricted to "categories we have not used" is impossible; the holdout
must be restricted by **sequence**, which is the sampling unit anyway.

---

## 4. What a valid holdout requires

1. **Source authorization** (D-14): unused banana sequences, fresh upstream CO3D sequences, or uCO3D
   with its own ADR. All three require acquisition authorization; none is available.
2. **Sequence-disjointness from all 1,019 exposed sequences**, checked with
   `ExposureLedger.check_proposed_holdout`, not by inspection.
3. **Frame identity** for every row (S-11) and a frozen frame-selection rule (all available frames,
   no padding — the Stage 1C variable-length policy).
4. **Content-addressed provenance**: per-frame SHA-256, source archive, byte range, annotation
   manifest root, and a sealed-manifest hash.
5. **A named custodian** and an access procedure. No custodian is named today.
6. **A frozen preregistration hash before sealing**, and a one-shot open after all Stage 8 artifacts
   are frozen.

---

## 5. Prepared sealing tooling (tested, not executed)

`rhan_atlas/data/holdout.py` — 12 tests in `tests/test_rhan_atlas_holdout.py`, all passing:

| Function | Behaviour |
|---|---|
| `ExposureLedger.check_proposed_holdout` | returns clean/overlap counts, overlapping ids, and which historical partition each belongs to |
| `seal_holdout` | refuses empty rows, unnamed custodian, missing preregistration hash, missing `confirmatory_holdout` authorization, any exposed sequence, duplicate or anonymous frames; otherwise returns a sealed manifest with sorted rows, sequence/frame counts, `rows_sha256`, and `seal_sha256` |
| `verify_sealed_holdout` | recomputes the seal; raises `HoldoutNotConstructed` for a placeholder, `HoldoutIntegrityError` on tampering or count mismatch |
| `open_holdout` | requires a matching preregistration hash, an authorization record, and a token; refuses a manifest already opened or consumed |
| `mark_opened` | appends the access entry, sets `status=consumed`, recomputes the seal |
| `not_constructed_manifest` | the honest placeholder, which cannot be opened |

The tooling deliberately has no "force" path and no way to bypass the exposure check.

### 5.1 Limitation, stated plainly

`open_holdout` returns an access entry but does not itself persist it; single-use depends on the
caller writing `mark_opened` output before any data is released. For a confirmatory run this is not
good enough on its own. The custodian procedure must therefore specify: the sealed manifest is stored
read-only; opening writes an access record to an append-only ledger and re-hashes the manifest under a
lock **before** returning any frame; a second attempt fails against the persisted state. This
requirement is part of Stage 6 exit, not something the library can guarantee by itself.

---

## 6. Conservation of excluded partitions

Stage 1C quarantined 152 constant frames (all in test) and one apple validation sequence. The ledger
records the quarantined sequence explicitly (it is exposed via the pilot), and the 522 test frames
accessed are distinguished from the 674 acquired, so the 152 excluded frames are neither counted as
evaluated nor silently reintroduced. Any future manifest must carry the same exclusion record, and
`build_annotation_manifest` includes the exclusion list in the root hash.

---

## 7. What was not done

- No holdout was constructed. No sequence list was selected.
- No holdout was opened, peeked at, or used for planning.
- No acquisition was performed for the holdout.
- No custodian was appointed, because that is an owner/institutional act.
- No existing manifest or historical result was modified.

`research/stage1d_m4_dataset_v1/sealed_test_manifest.json` still reads `{"status":
"not_constructed"}`, and remains the authoritative statement that no confirmatory population exists.

---

## 8. Exit criteria

Stage 6 completes only when:

1. D-14 is recorded with an authorized source and acquisition budget;
2. a sequence list disjoint from all 1,019 exposed sequences is verified by the ledger tooling;
3. provenance hashes, custodian, storage location, and the append-only access ledger exist;
4. the preregistration artifact is frozen and its hash is embedded in the sealed manifest;
5. the sealed manifest is stored read-only and verified, and the holdout remains **unopened**.

Item 5 is where Stage 6 stops: a sealed, unopened holdout is the deliverable. Opening it is Stage 9.

---

## Provenance

- Ledger: `14_VALIDATION/G5_HOLDOUT_EXPOSURE_LEDGER.json` (§ header hashes).
- Building evidence: paths in §2.
- Tooling: `rhan_atlas/data/holdout.py`; 12 tests passing.
- Blocker: `WAVE_03_G5_EXTERNAL_BLOCKERS.md`; `G5_EXTERNAL_AUTHORIZATION_AUDIT.md` R-04.
- ADR: `16_ARCHITECTURE_DECISIONS/ADR_016_G5_SCOPE_RECONCILIATION.md` D-10 (exposure statement),
  D-14 (holdout source).
- No holdout constructed or opened. No commit. G5 NOT RUN.
