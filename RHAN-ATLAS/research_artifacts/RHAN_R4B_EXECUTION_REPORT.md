# RHAN_R4B_EXECUTION_REPORT

**Date:** 2026-12-01
**Status:** ACTUAL (experiment executed)
**Track:** Isolated R4b development research. R3c preserved.
**Script:** `scripts/r4b_native_reconstruction.py`
**Results:** `RHAN_R4B_RECONSTRUCTION_RESULTS.json`, `RHAN_R4B_ABLATION_RESULTS.json`

## 1. Objective

Test native-resolution (37x37x768) DINOv2 feature reconstruction from a small number of glimpses, addressing the methodological gap that the initial R4 prototype reconstructed the already-compressed 8x8 R3c representation. Decide whether R4 should proceed to detection integration.

## 2. Data reconciliation

- R3 consumed: 239 sequences. R4 prototype consumed: 80 sequences (60 train + 20 eval). Truly unused remaining: 20 sequences.
- R4b uses only the 20 remaining sequences (sequence-disjoint from R3 and R4). 4 frames per sequence = 80 frames. Split 64 train / 16 eval (16 train seqs / 4 eval seqs).
- No consumed R3/R4 evaluation frames reused. No holdout accessed.

## 3. Setup

- Teacher: frozen DINOv2 ViT-B/14 (SHA-256 `0b8b82f8...8c73`), layer 12, 518x518 input -> 37x37x768 native (no pooling).
- Standardization: per-position (37x37) per-channel (768) z-score from train teachers only.
- Loss: MSE in standardized space, summed over glimpses (supervision after every glimpse).
- Canvas: 37x37 grid; D in {128, 256}; read/write cross-attention + self-attention over glimpse tokens + RMSNorm.
- Glimpses: 4 per frame in training; eval at 1, 2, 4. Fixations/zooms random but identical across tokenization modes.
- Epochs: 6. Device: RTX 4060. Runtime: 82.3s. Peak GPU: 0.54 GB.

## 4. Results (cosine similarity, eval set, n=16)

| Configuration | 1 glimpse | 2 glimpses | 4 glimpses |
|---|---|---|---|
| A. Whole-frame teacher (upper bound) | 1.000 | 1.000 | 1.000 |
| B. Static single glimpse (approx) | 0.378 | — | — |
| C. Uniform crop-and-resize + canvas (D=128) | 0.378 | 0.378 | 0.376 |
| E. Foveated + canvas (D=128) | 0.363 | 0.363 | 0.363 |
| E. Foveated + canvas (D=256) | 0.360 | 0.360 | 0.361 |
| D. Foveated, no canvas (D=128) | 0.393 | 0.389 | 0.390 |

MSE (raw features, mean): uniform D128 4-glimpse 2.562; foveated D128 4-glimpse 2.592; no-canvas 2.521.

## 5. Key findings

1. **No glimpse-count gain.** Across all configurations, 1 vs 2 vs 4 glimpses give essentially identical cosine (~0.36-0.39). Additional glimpses do not improve reconstruction. This reproduces the initial R4 negative signal at native resolution. The canvas as implemented does not accumulate spatial information across glimpses.

2. **No-canvas decoder beats canvas.** The single-pass no-canvas decoder (0.390) outperforms the persistent canvas (0.363) at 4 glimpses. The read/write canvas is currently a liability, not an asset — likely due to weak writes overwriting/blurring and insufficient capacity/training.

3. **Uniform crop-and-resize slightly beats foveated.** 0.376 vs 0.363. The foveated radial sampling did not improve reconstruction; its broader (coarser) periphery may dilute the foveal signal. The foveated tokenizer needs further design (e.g., explicit multi-scale compositing with non-overlapping regions) before it can be claimed superior.

4. **D=256 does not help.** 0.360 vs 0.363 (D=128). Capacity is not the binding constraint; geometry/accumulation is.

5. **Observed vs unobserved (uniform crops).** Observed-region MSE 2.60 vs unobserved 2.49 (4 glimpses) — observed regions are slightly worse, indicating the canvas does not preferentially improve where it looks. Foveated observed mask covers the whole frame (periphery samples everything), so no unobserved split exists for foveated; this is a real property of foveated sampling, not a bug.

6. **Distance-from-fixation:** error is roughly flat across distance bins (see JSON `distance_bin_mse`), confirming no foveal advantage.

7. **Collapse check:** canvas feature std ~ (see JSON `feature_variance_mean`) is nonzero; no total collapse, but no accumulation.

## 6. Interpretation

The native-resolution experiment confirms the initial R4 negative signal is not an artifact of 8x8 pooling. The bottleneck is not resolution or capacity but the **accumulation mechanism**: the canvas's residual write cross-attention does not reliably add new spatial information, and additional glimpses neither help nor (much) hurt. This is consistent with the audit finding that (a) there is no per-glimpse reconstruction supervision in the original prototype (fixed here, yet still no gain), (b) scale is weakly encoded, and (c) writes lack gating/provenance.

## 7. Recommendation

**Do NOT proceed to detection integration yet.** Native-resolution reconstruction does not demonstrate a credible information-accumulation effect. Required before detection:
- Redesign the write mechanism (gated writes, per-glimpse loss already added, provenance-aware accumulation, no silent overwrite).
- Scale-aware positional encoding with DINOv2-compatible scene-relative rotations (SR-RoPE equivalent for 14-stride).
- Learned glimpse policy (VOI/uncertainty) instead of random fixations, with stopping.
- Verify accumulation on a held-out metric (e.g., observed-region MSE must improve with glimpse count).

R4 remains an isolated development track. R3c baseline untouched. No detection integration, no holdout access, no commits.

## 8. Boundaries respected

- R3c checkpoint untouched.
- Only 20 previously-unused sequences used; no consumed R3/R4 eval frames reused.
- No ADR-016/Option B/S-02 changes.
- No holdout access, no H-7/H-8, no confirmatory G5, no Git commits.
- All results labeled ACTUAL.

## 9. Label

ACTUAL (experiment executed on RTX 4060, 82.3s).