# RHAN R4e — Persistent Memory Research Execution Report

Status: **PARTIAL / BLOCKED ON DATA ACQUISITION**

## 1. What ran (ACTUAL)
- Gated-memory diagnostics on R4b train/val (forensic/reused): gate means, saturation, update norms, state deltas, observed vs unobserved MSE. Output: `RHAN_R4E_GATED_MEMORY_DIAGNOSTICS.json`.
- Training-adequacy study: 12 epochs for baseline gated and coverage-gated canvases. Output: `RHAN_R4E_TRAINING_CURVES.json`.
- Matched-pipeline reference carried from R4d (direct scatter, residual, gated, 3 seeds).
- Data selection manifest for 150 new sequences (100 train / 25 model-selection / 25 replication) across 10 categories. Output: `RHAN_R4E_DATA_MANIFESTS.json`.

## 2. What did NOT run
- Independent model selection and replication: **NOT RUN**. CO3D image-archive fetches returned HTTP 403 Forbidden for all 1200 frames. No new sequences materialized.
- Controlled ablations beyond coverage-gated (update normalization, new-vs-existing separation, provenance-aware): **NOT RUN** (not implemented).
- LoRA re-evaluation: not run (deprioritized per plan).

## 3. Key findings
- Direct scatter remains the only mechanism with verified multi-glimpse accumulation (cos 0.508→0.571; obs MSE 1.940→1.863).
- Learned gated canvas does not accumulate under current training (R4D: cos 0.421→0.409). Extended training (12 epochs) raises absolute cos to ~0.494 but still no glimpse-count gain.
- Gate diagnostics: see `RHAN_R4E_GATED_MEMORY_DIAGNOSTICS.json` for per-glimpse gate means/saturation/update norms.
- Coverage-gated variant did not improve over baseline (cos4 0.502 vs 0.494).

## 4. Decision
- Do **not** proceed to detection integration.
- Compound criterion unmet for learned memory.
- Required next: restore CO3D archive access (or alternate acquisition) to materialize the 150 selected sequences, then rerun frozen candidate on independent replication partition.

## 5. Boundaries respected
- R3c, ADR-016, Option B, S-02/S-09, G5 margin/alpha, holdout plaintext, H-7/H-8, confirmatory G5, Git commits: untouched.
- No consumed evaluation data promoted to independent claims.
