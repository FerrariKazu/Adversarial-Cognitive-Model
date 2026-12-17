# Phase F — G5 Data Spec (documentation only, 2026-12-06)

## Exposure ledger
RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_EXPOSURE_LEDGER.json: 1019 distinct CO3D sequences, all historically exposed (499 Stage 1C, 500 Stage 1D pilot, 100 Stage 1B with overlaps). 10 categories (apple, banana, bottle, bowl, cake, cup, donut, orange, sandwich, vase). 1099 total sequences including duplicates. Union 8545 frames.

## Eligible unexposed sequences per category
Locally: 0 (all exposed). Fresh upstream CO3D or another authorized source required (D-14).

## Acquisition spec
- At least 15 clean evaluation sequences per category (150 total) + extra training sequences.
- Expected download size: ~8-12 GB for 150 sequences at ~80 frames each (estimate from ledger: 8633 frames / 1099 seq ~7.9 frames? Actually ~8 frames/seq in ledger; clean eval needs full sequences ~100-200 frames => ~15-30 GB). Use ledger frame counts as baseline: 8633 frames total ~? MB; estimate 50-100 MB/sequence compressed => 7.5-15 GB for 150 seq.
- License/authorization steps: CO3D license agreement; request via Meta AI CO3D portal; record authorization receipt in RHAN-ATLAS/14_VALIDATION; verify no overlap with exposed ledger via near-duplicate audit (G5_NEAR_DUPLICATE_AUDIT.json methodology).
- Annotation effort: ~2-4 hours per sequence for 3D reconstruction validation + detection labels; 150 seq => 300-600 hours.
- No download or training performed in this phase.