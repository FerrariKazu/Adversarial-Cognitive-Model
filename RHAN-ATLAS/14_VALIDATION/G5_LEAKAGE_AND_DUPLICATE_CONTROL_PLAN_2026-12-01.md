# G5 Leakage and Duplicate-Control Plan (2026-12-01)

**Status:** PLAN (preparation only) · **No acquisition performed**
**Companion:** `G5_DEV_EXPANSION_ACQUISITION_MANIFEST_FINAL.json`

## Controls

1. **Sequence-disjoint split:** train/validation/test partitions share no sequence. Expansion adds
   sequences to train only; validation and test partitions are not modified.
2. **No holdout touch:** confirmatory holdout images, masks, labels and outcomes are never
   consulted for selection, sampling or annotation (D-10 in force).
3. **No pilot reuse:** expansion sequences are not reused as confirmatory sequences; pilot
   sequences (development only) are never reused as confirmatory.
4. **Deterministic selection:** selection order by content hash, recorded and reproducible; no
   post-hoc selection after seeing outcomes.
5. **Manifest hash:** expanded frame manifest SHA-256 recorded in the preregistration before any
   evaluation.
6. **Near-duplicate audit:** expanded sequences pass the same H-2 near-duplicate audit before
   admission; single-valued frames recorded as non-evidential but retained.
7. **Known same-object groups:** `apple_12_108_643__12_104_640` and
   `orange_120_14053_27893__120_14058_28338` must not straddle splits; both members
   quarantined. Verified not to straddle.
8. **Cross-split content duplicate audit:** mask and image SHA-256 compared across splits;
   empty result required.
9. **Quarantine applied:** quarantined sequences excluded from selection.
10. **Many-view exclusion:** `set_lists_manyview_test_0` sequences excluded (OD-D14-3).

## Acquisition sequence (once authorized)

1. Verify authorization records signed and transcribed.
2. Acquire only approved development sequences (the 100 listed in the final manifest).
3. Preserve source and file hashes (CRC32 + SHA-256 per member).
4. Apply single-valued-frame and duplicate screening.
5. Verify no leakage against training, calibration, pilot, holdout boundaries.
6. Generate mask-derived boxes using frozen mask-bbox-v1.
7. Recompute DINOv2 features (checkpoint `0b8b82f8…8c73`).
8. Produce new content-addressed training manifest.

**No holdout plaintext or annotations accessed at any step.**