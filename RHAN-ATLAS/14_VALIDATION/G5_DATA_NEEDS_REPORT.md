# G5 Data-Needs Report — Improving RHAN (no training performed)

**Status:** OWNER-REQUESTED REPORT · DEVELOPMENT-ONLY · NO TRAINING · NO HOLDOUT ACCESS · NO GIT COMMIT
**Date:** 2026-12-06
**Owner:** Youssef Mekky (signature "Mekky provided")
**Purpose:** state what data, supervision, and compute would be needed to produce an improved RHAN candidate that can clear the reconsideration bar (dev point Δ2 ≥ 0.15 AND LCB95(Δ2) ≥ +0.10), without performing any training now.

## 1. Current evidence (exploratory, not confirmatory)

- Trained.pt on 99 expansion sequences: Δ2 point 0.1480, LCB95 0.0989.
- Pooled (20 pilot + 99 expansion = 119 seqs): Δ2 0.14435, LCB95 0.09874, replicate SE 0.02812.
- Five-checkpoint sweep (same 99 seqs, registered prototype, frozen T=0.4385987576976335, 10k bootstrap, seed 20261205): trained.pt 0.1480/0.0989, r3.pt 0.1360/0.0835, r3b.pt 0.0979/0.0464, r3c.pt 0.0996/0.0550, r2.pt 0.0327/−0.0037.
- None clears +0.10 at LCB. Best candidate (trained.pt) is ~0.001 LCB short of the margin and ~0.002 point short of the 0.15 reconsideration point threshold.

Conclusion: improvement must come from better supervision/model capacity, not from more dev sequences (the 40 unexposed development sequences cannot validate a +0.10 effect; adding them would narrow SE modestly but cannot turn 0.148 into ≥0.15 with the current model).

## 1.1 Calibration temperature (T) — must be refit for any new candidate

The current calibration temperature **T = 0.4385987576976335** (interpretation B) was fitted on validation for the **registered prototype** (R3 training only, 79 sequences). It is **not** portable: any new candidate model (improved heads, new checkpoint) must refit T on the validation split under interpretation B before evaluation. Carrying 0.44 over to a new candidate is invalid (calibration artifact manifest-hash / checkpoint-hash binding; `CalibrationArtifact.fit` raises on split mismatch). The refit is a validation-only step and requires the validation split to be frozen and disjoint from train.

## 2. Supervision gaps (from C2 feasibility audit; unchanged)

- No box, mask, color, or visibility supervision exists in the current manifest (`STAGE1B_ACQUISITION_MANIFEST.json`, 767 records, 480/160/127 train/val/test).
- `camera_name` is null; no filename-derived provenance permitted.
- Color family has no valid labels anywhere in CO3D development records.
- Visibility is synthetic-only.
- Objectness is not an existence target; missed detection is not `entity_present=0` without a detection-probability/visibility model.
- **Manifest discrepancy (767 vs 1,145 JPEGs) — resolved as a provenance gap, not a data defect.** See `WAVE_03_G5_CLOSURE_PROPOSAL.md` §3.4 and §4.2. The two disagreeing records are (a) `research/stage1b_evidence_integration_v1/STAGE1B_ACQUISITION_MANIFEST.json` (767 records: 384 apple + 383 bottle, train 480 / val 160 / test 127; SHA-256 `78d31aad…77b5f14`; 0 missing, 0 bad, 0 train/val/test overlap) and (b) the local directory `data/co3d` containing 1,145 JPEGs (384 apple + 383 bottle + 378 banana). The 378 banana JPEGs are **extra** relative to the manifest: they have no manifest record, no content-hash, and no approved sequence-disjoint split (D-01). The manifest's 767 records are all present locally with matching hashes, so nothing is missing from the manifest side. Whether any of these belong to the G5 statistical-calibration sets: the 767 apple/bottle records are the Stage 1B partition (historically exposed; 100 sequences, 767 frames) and some of those sequences (e.g. apple `12_108_643`) also appear in the development evaluation (pilot/expansion) sequences — they are already exposed and cannot serve as confirmatory evidence. The 378 banana JPEGs are exposed via Stage 1C/Stage 1D pilot. **None** of the 767 or 378 belong to the sealed holdout (freshly acquired, disjoint from all 1,019 exposed sequences) and **none** are among the 40 unexposed development sequences (those are separate, unacquired CO3D sequences). **No reported result is affected:** pilot/expansion Δ2, the pooled development estimate, calibration T, and the sealed holdout frame-manifest hash (`4d02a0959721f224348c8744f9c71357161f0012621a9dc41576d0ba1dca02ee`) are computed from CO3D sequence-level evaluation artifacts and are independent of the Stage 1B JPEG manifest. The only consequence is that banana cannot enter perception G5 until a banana manifest with content hashes and a sequence-disjoint split is added (D-01), or banana is excluded from G5-v1.

## 3. Data needs (what would have to be acquired/annotated)

- **Box/mask supervision for train/val**: required to train detection heads (ambition 9). Currently zero. Needed for the 480 train + 160 val sequences at minimum; more is better for variance reduction.
- **Color labels**: none exist anywhere in CO3D development records. Either (a) acquire color-annotated sequences, or (b) formally declare color head out of scope with documented justification (ambition 9 / ADR-016 deferred items).
- **Visibility labels / model**: currently synthetic-only. Need real visibility annotations or a detection-probability model to support existence claims.
- **Manifest reconciliation**: resolve 767 vs 1,145 JPEG discrepancy before any new acquisition (feasibility audit requirement 1).
- **Additional annotated sequences**: to improve the model meaningfully, target ≥ 2× the current train count (i.e., ~1000+ train sequences with box/mask labels) so the model sees more category/pose diversity; exact number is a planning estimate, not a frozen requirement.
- **Near-duplicate audit + exposure ledger** for any new sequences (H-2 procedure) to preserve holdout independence; custodian (Mekky) reservation and sealing.

## 4. Compute needs (no training performed here)

- **Feature extraction**: DINOv2 ViT-B/14 tile features for any new sequences (GPU, hours scale; 99 seqs ≈ 790 frames already extracted).
- **Inference for RHAN + comparators**: prior-only baseline and DINOv2 prototype (registered construction, R3 training only, 79 seqs) on new dev sequences; ~minutes-to-hours on GPU.
- **Training (if pursued)**: box/mask/color/visibility heads require GPU training runs (epochs × data); not performed here and not authorized by this report. Budget TBD by owner; would need a separate authorization record (data use, storage, dataset licensing) as in `G5_DEV_DATA_EXPANSION_AUTHORIZATION_RECORDS.json`.
- **Bootstrap/eval**: 10,000-resample, seed 20261205, ~seconds per run on CPU; trivial.

## 5. What would NOT help (per feasibility audit)

- More dev sequences alone (40 unexposed) cannot validate +0.10; the bottleneck is supervision, not sample count.
- Re-running the existing pipeline on the same data cannot improve Δ2 (deterministic given checkpoint + frozen T).
- Changing the margin, threshold, or comparator post-hoc is forbidden (crash policy).
- Pooling R2/R3c pilots (different model variants) without re-evaluation on the current checkpoint is invalid.

## 6. Recommended (non-binding) next steps for the owner (improvement roadmap)

Training is specified once here (and referenced, not re-listed, in `WAVE_02_C2_G5_FEASIBILITY_AUDIT.md` §3 item 3); do not duplicate it across documents. Calibration T is **not** carried over: any new candidate must refit T on validation under interpretation B (current T = 0.4385987576976335 applies only to the registered prototype).

1. Resolve manifest discrepancy (767 vs 1,145) and acquire box/mask annotations for train/val (feasibility audit reqs 1–2).
2. Decide color/visibility scope (implement heads or formally defer with justification).
3. Train heads on train/val only; calibrate on validation only (interp B, **refit T for the new candidate**). Requires separate authorization (D-10 / R-03); not performed by this report.
4. **Build a clean evaluation set** before the reconsideration bar is applied: at least 15 annotated sequences per category (150 total across 10 categories), never used in training or tuning. The inventory can supply only **40 annotated, unexposed sequences (4 per category)** today (all masked, 160 frames). To reach 150: acquire ~110 additional fresh CO3D sequences (or uCO3D under D-11) with masks/annotation archives, derive boxes with a declared threshold, run the near-duplicate audit (H-2) and exposure ledger, and reserve them under custodian control. Storage: ~14.6 GB for the reference frames plus 66–117 GB compressed for mask/annotation archives; annotation effort: mask/box verification on ~880 additional frames. (License questions are out of scope per owner instruction; storage and annotation effort are the binding constraints.)
5. Re-run the dev evaluation on the improved candidate **using the clean evaluation set**; check against the reconsideration bar (point Δ2 ≥ 0.15 AND LCB ≥ 0.10).
6. Only if (5) passes, freeze H-7 and issue H-8; otherwise report "not shown" and iterate or close.

No training, no holdout access, no freeze, no H-8, no commits performed by this report.