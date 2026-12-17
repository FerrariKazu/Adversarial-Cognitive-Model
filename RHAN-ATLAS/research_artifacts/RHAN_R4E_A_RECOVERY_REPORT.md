# RHAN R4e-A — Recovery and Forensic Audit Report

Date: December 2, 2026. Status: **PARTIAL / BLOCKED ON DATA ACQUISITION (recovery in progress)**.

## 1. What did the previous R4e experiments actually demonstrate?

- **R4b reused-data diagnostics (forensic):** A 4-epoch gated canvas on 12 train / 4 val seqs (48/16 frames) shows gate means ~0.09, ~45% low saturation, no high saturation; update norms ~90-110; state deltas shrink across glimpses; observed-region MSE (2.555) > unobserved (2.299). **No accumulation.**
- **R4e training-adequacy (12 epochs):** Baseline gated cos@4 = 0.494; coverage-gated = 0.502. Neither shows glimpse-count gain (coverage-gated cos1=0.510 > cos4=0.502).
- **R4d (inherited):** Direct scatter is the only verified multi-glimpse accumulation (cos 0.508→0.571; obs MSE 1.940→1.863, 3 seeds). All learned canvases fail to accumulate.
- **Genuinely new data:** none.

## 2. What data and checkpoints were reused?

- 16 R4b sequences (12 train / 4 val), 64 frames, 4 frames/seq, reused by R4e and R4d. No new CO3D sequences materialized.
- No learned-model checkpoints persisted (R4c/R4d/R4e); metrics from in-memory finals; reproducibility via seeds + scripts.
- Backbone: frozen DINOv2 ViT-B/14, SHA-256 `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`.

## 3. Is the coverage-gating interpretation supported?

- **No.** The 0.008 cos difference (0.494 vs 0.502) is not meaningful: the coverage-aware gate is not actually differentiated in code; coverage-gated cos1 (0.510) > cos4 (0.502) (no accumulation); models differ only in random init. Coverage gating is neither demonstrated superior nor worse. It is not a valid ablation. Paired 4-epoch diagnostic (n=16): mse4−mse1 = +0.083±0.063; observed-region MSE 2.555 > unobserved 2.299.

## 4. Why did the CO3D requests return 403?

- **Client/request implementation problem.** The prior acquisition used direct frame URLs (`…/co3dv2_231130/<cat>/<seq>/images/frame*.jpg`), which the host (CloudFront/S3) denies with 403 `AccessDenied`. DNS resolves (18.66.196.x), TLS 1.3 succeeds, and the same host serves the official zip archives via byte-range requests with HTTP 206 and valid CRC32. The official mechanism (local CD indexes + byte-range on `*.zip` archives) works and is proven by candidate/reference acquisitions (316 seqs / 2040 frames complete). See `RHAN_CO3D_403_DIAGNOSTIC.json` and `logs/co3d_403_diagnostic.log`.

## 5. Can the official source now provide the required data?

- **Yes.** All 150 selected sequences are present in the local CD indexes; a sample byte-range fetch returned a valid JPEG with matching CRC32. The source can deliver via the official archive/byte-range mechanism. No third-party mirrors used. Model training remains paused pending materialization.

## 6. Is the 150-sequence design adequate, or should it be revised?

- **Revise to 200 (Option B).** The 150-design has balanced training (10/cat) but only 2-3 seqs/category in each evaluation partition, inadequate for per-category claims and underpowered for pooled LCB95 thresholds. Option B (100 train / 50 model-selection / 50 replication, 5/cat in eval partitions) is adequate, assuming eligibility/dedup audit passes. Original manifest preserved; reconciled proposal in `RHAN_R4E_DATA_MANIFESTS_RECONCILED.json`.

## 7. What is the exact next executable experiment?

1. Materialize the (150 or 200) selected sequences via the official byte-range mechanism, verify CRC32/SHA-256, check category representation, same-object separation, and near-duplicate contamination. Keep replication partition untouched.
2. Rerun the frozen candidate (gated canvas, 12-epoch) on the independent model-selection partition, then on the replication partition.
3. Only if accumulation appears on independent data, proceed to update-normalization / new-vs-existing / provenance-aware ablations and reconsider detection integration.
4. Direct scatter remains the reference accumulation baseline throughout.

## Verified findings vs hypotheses vs unresolved

- **Verified:** official source delivers via byte-range archives (206 + CRC ok); prior 403 was client mechanism; no learned accumulation; direct scatter accumulates (R4d, 3 seeds); coverage gating not a valid ablation.
- **Hypothesis:** longer training / per-glimpse loss weighting / capacity may enable gated accumulation (not yet tested).
- **Unresolved:** independent replication (blocked until materialization); update-normalization, new-vs-existing separation, provenance-aware updates (not implemented); LoRA re-evaluation; scene-coordinate PE; CO3D geometry extraction.

## Boundaries respected

R3c, ADR-016, Option B, S-02/S-09, G5 margin/alpha, holdout plaintext, H-7/H-8, confirmatory G5, Git commits: untouched. No detection integration. No consumed pilots re-tuned.

## Deliverables produced

- `RHAN_R4E_FORENSIC_AUDIT.json` + `RHAN_R4E_FORENSIC_AUDIT_REPORT.md`
- `RHAN_CO3D_403_DIAGNOSTIC.json` + `RHAN_CO3D_403_DIAGNOSTIC_REPORT.md` (this report) + `scripts/co3d_403_diagnostic.py` + `logs/co3d_403_diagnostic.log`
- `RHAN_R4E_DATA_MANIFESTS_RECONCILED.json` + `RHAN_R4E_SAMPLING_DESIGN_REPORT.md`
- `RHAN_R4E_ACQUISITION_RECEIPT.json`
- `RHAN_R4E_A_RECOVERY_REPORT.md` (this file)
