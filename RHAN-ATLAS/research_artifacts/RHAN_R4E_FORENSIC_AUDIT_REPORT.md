# RHAN R4e — Forensic Audit Report

Status: **ACTUAL (forensic audit of existing artifacts; no new experiments run)**

## 1. What the previous R4e experiments actually demonstrated

- **R4b reused-data diagnostics (forensic):** Gated-memory diagnostics on 4 val sequences (16 frames) from the R4b population, using a 4-epoch gated canvas trained on 12 train sequences (48 frames). Gate means ~0.09, ~45% low saturation, no high saturation; update norms ~90-110; state deltas shrink from glimpse 1 to 4; observed-region MSE (2.555) exceeds unobserved-region MSE (2.299). **No accumulation demonstrated.**
- **R4e training-adequacy (12 epochs):** Baseline gated canvas reaches cos@4 = 0.494 (from ~0.42 R4d 4-epoch). Coverage-gated variant reaches 0.502. Both track only cos@4 per epoch; full per-glimpse metrics only at final. Neither shows glimpse-count gain (coverage-gated cos1=0.510 > cos4=0.502).
- **R4d inherited:** Direct scatter is the only mechanism with verified multi-glimpse accumulation (cos 0.508→0.571; obs MSE 1.940→1.863, 3 seeds). All learned canvases fail to accumulate.
- **Genuinely new data:** NONE. No new CO3D sequences materialized; independent replication NOT RUN.

## 2. Data and checkpoints reused

- R4b population: 16 sequences (12 train / 4 val, seq-disjoint), 64 frames total, 4 frames/seq.
- R4e reused exactly those 16 sequences; no new data.
- R4d reused the same 16 sequences with 3 seed-varied 12/4 splits.
- No learned-model checkpoints persisted for R4c/R4d/R4e; metrics come from in-memory final models. Reproducibility relies on seeds + scripts.
- Backbone: frozen DINOv2 ViT-B/14, SHA-256 `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`, layer 12, no fine-tuning for primary targets.

## 3. Training/eval overlap

- R4e diagnostics: train seqs = first 12 of sorted remaining; val seqs = next 4. **No overlap** (seq-disjoint). But split is a single fixed partition, not seed-varied.
- R4d: 3 seeds, each shuffles the 16 seqs into 12/4. Val sets differ across seeds; not the same eval set as R4e's fixed split.

## 4. R4b validation data influence on model selection

- Yes. Model selection was performed on reused R4b val (4 seqs) because no independent model-selection partition existed. `RHAN_R4E_MODEL_SELECTION_RESULTS.json` is explicitly forensic/reused. Frozen candidate evaluated on R4b val, not independent data.

## 5. Seeds

- R4e gate diag: seed 20261204, 4 epochs.
- R4e 12-epoch baseline & coverage: seed 20261204, 12 epochs.
- R4d: seeds 20261204, 20261205, 20261206, 4 epochs.
- R4c: seed 20261204.

## 6. Evaluation conditions identical?

- No. R4d uses 3 shuffled splits; R4e uses one fixed split; 12-epoch curves track only cos@4/epoch; coverage-gated is not a controlled ablation (identical architecture, different init, no differentiated gate logic). Direct-scatter and learned-canvas metrics are different quantity families.

## 7. Coverage-gating discrepancy (0.494 vs 0.502)

- Difference: +0.0074 cos, −0.0085 obs MSE. Not meaningful: coverage-aware gate not actually differentiated in code; coverage-gated cos1 (0.510) > cos4 (0.502) (no accumulation); models differ only in random init. Coverage gating is neither demonstrated superior nor worse. It is **not a valid ablation** of coverage gating.
- 4-epoch gated diagnostic (n=16 val frames, paired): mse1=2.421±0.067, mse2=2.421±0.084, mse4=2.504±0.119; mse4−mse1=+0.083±0.063. Observed-region MSE 2.555 > unobserved 2.299. Adding glimpses does not reduce error.

## 8. Direct-scatter provenance

- Cosine 0.508→0.571 and observed MSE 1.940→1.863 are **inherited from R4d** (3-seed mean, direct_scatter). They are **not** newly reproduced R4e results and must not be presented as such.

## 9. Conclusion

- No learned-memory accumulation demonstrated. Compound criterion (LCB95(Δ1)>+0.10 AND LCB95(Δ2)>+0.10) unmet. Direct scatter remains reference baseline. Independent replication outstanding. Detection integration not recommended.
- Machine-readable details: `RHAN_R4E_FORENSIC_AUDIT.json`.
