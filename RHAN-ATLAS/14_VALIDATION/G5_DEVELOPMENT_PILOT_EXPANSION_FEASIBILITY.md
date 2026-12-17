# G5 Development Pilot Expansion Feasibility

**Status:** DEVELOPMENT-ONLY · NO HOLDOUT ACCESS · NO GIT COMMIT

## 1. Source inventory

- Total inventory sequences: 1,017 (D-10 audit).
- Splits (current): train 100 (788 frames), calibration 20 (80 frames), pilot 20 (80 frames).
- Masks available: 337 sequences (train 230 / cal 57 / pilot 50) — D-10 audit.
- DINOv2 feature cache: present for development sequences.
- Annotations: `G5_DEV_ANNOTATION_MANIFEST_ALL.json`.

## 2. Exposure status

- Exposure ledger: `G5_HOLDOUT_EXPOSURE_LEDGER.json`; quarantine applied (2 sequences).
- Sequence-disjointness verified: cross-split content duplicates = 0.
- Holdout (316) is sealed and never read. Additional development sequences must be verified against exposure ledger before use.

## 3. Eligibility for expansion

Potentially eligible additional development sequences exist (inventory 1,017 vs 140 used). But eligibility requires:
- Sequence-disjoint from train/cal/pilot/holdout (exposure ledger check).
- First-token group exclusion.
- Near-duplicate audit.
- Mask availability (337 have masks; more may be acquirable).
- Annotation availability.
- DINOv2 features (can be extracted).
- Same 4 frames/sequence protocol.
- Same evaluator semantics.

R2/R3/R3C pilots (100 seqs each) concern different model variants; they may only be used if the current fixed checkpoint + both comparators are re-evaluated on them with identical evaluator. Historical deltas from different checkpoints must NOT be pooled.

## 4. Feasible expansion plan (exploratory, not confirmatory)

If eligible sequences are found:
- Use existing fixed RHAN checkpoint (hash 1126ed94...), no retraining.
- Use existing prior-only baseline and DINOv2 prototype.
- Identical evaluator (S-04 matching, AP50, S-02 estimand).
- Identical 4 frames/sequence.
- Verify sequence-disjointness via exposure ledger.
- Purpose: estimate category-specific paired variance more reliably.
- Do NOT access holdout. Do NOT use pilot results to change margin/comparators.

## 5. Conclusion

Additional development data likely exists in the inventory but requires exposure-ledger verification and annotation/mask acquisition. A larger development pilot is feasible in principle but needs authorization and effort. It does NOT resolve the confirmatory sample-size gap (needs ~1390–2354 independent sequences).
