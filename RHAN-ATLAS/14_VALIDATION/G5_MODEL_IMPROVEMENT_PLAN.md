# G5 Model Improvement Plan (one page, ordered by effort)

**Status:** PLANNING ONLY · NO TRAINING · NO HOLDOUT ACCESS · NO GIT COMMIT · 2026-12-06
**Owner:** Youssef Mekky (signature "Mekky provided")
**Goal:** produce an improved RHAN candidate that clears the reconsideration bar (dev point Δ2 ≥ 0.15 AND LCB95(Δ2) ≥ +0.10) on development data, so the holdout may be considered. Holdout stays sealed until then.

**Current best:** trained.pt — Δ2 0.1480 / LCB95 0.0989 (99 seqs); pooled (119 seqs) 0.14435 / 0.09874. Five-checkpoint sweep disclosed. Labelled EXPLORATORY, not confirmatory.

**Hard boundaries (unchanged):** no holdout access, no H-7 freeze, no H-8, no threshold/margin/comparator changes, no retraining on existing data, no commits. Calibration T is **not** carried over — refit on validation for any new candidate (current T = 0.4385987576976335 is prototype-only).

## Plan (lowest effort → highest effort)

| # | Step | Effort | Needs separate authorization? |
|---|------|--------|------------------------------|
| 1 | **Reconcile manifest (767 vs 1,145)** — record banana (378 JPEGs) provenance or exclude banana from G5-v1 (D-01). Documentation + hash record only. | Low | No (documentation) |
| 2 | **Decide color/visibility scope** — implement heads or formally defer with written justification (D-04/D-05). | Low | Yes (scope decision) |
| 3 | **Acquire box/mask supervision for train/val** — annotation archives + mask PNGs for apple/bottle/banana dev sequences only; derive boxes with declared threshold; verify 14/378 banana frame mismatches. | Medium | Yes (data use + storage, R-01/R-02) |
| 4 | **Build a clean evaluation set** — ≥15 annotated sequences per category (150 total), never used in training or tuning. Inventory supplies only **40** annotated, unexposed sequences (4/category). Acquire ~110 more (fresh CO3D or uCO3D under D-11): masks, boxes, near-duplicate audit (H-2), exposure ledger, custodian reservation. Storage ~14.6 GB reference + 66–117 GB compressed archives; annotation effort ~880 frames. | Medium–High | Yes (acquisition, custodian) |
| 5 | **Train heads on train/val only** (category + detection; box/mask if acquired); fit calibration on validation only (interp B, **refit T**). Freeze artifact bytes + SHA-256. | Medium | Yes (D-10/R-03 training; compute budget) |
| 6 | **Re-run development evaluation** on the improved candidate using the clean evaluation set (step 4); check reconsideration bar (point Δ2 ≥ 0.15 AND LCB ≥ 0.10). Report five-checkpoint-style sweep if multiple candidates. | Low–Medium | No (dev data only) |
| 7 | **If bar passes:** freeze H-7, issue H-8, run confirmatory once in authorized compute env. **If not:** report "not shown" as exploratory, iterate or close gate. | — | Yes (freeze/issue are owner/custodian actions) |

## What will NOT help (per feasibility audit)

- More dev sequences alone (40 unexposed) cannot validate +0.10; bottleneck is supervision.
- Re-running the existing pipeline on the same data cannot improve Δ2 (deterministic given checkpoint + frozen T).
- Changing margin/threshold/comparator post-hoc is forbidden.
- Pooling R2/R3c pilots without re-evaluation on the current checkpoint is invalid.

## Authorization summary (owner must grant separately)

- **R-01 (data use + storage)** — any new acquisition.
- **R-02 (masks)** — acquisition of `frame_annotations.jgz` / mask PNGs.
- **R-03 / D-10 (training)** — head training + calibration fitting.
- **R-04 / H-4 (sealing)** — holdout reservation/sealing (custodian).
- **D-11 (uCO3D)** — ADR before any uCO3D acquisition.
- **Freeze/issue (H-7/H-8)** — owner/custodian action, only after step 6 passes.

## Dependencies

1 → 3 → 5 → 6 → 7; 2 and 4 can run in parallel with 3. Step 4 (clean eval set) must complete before step 6 (reconsideration bar). No step accesses the holdout. No step requires a Git commit.

*No training, acquisition, or holdout access performed by this plan; it is a specification for owner authorization.*