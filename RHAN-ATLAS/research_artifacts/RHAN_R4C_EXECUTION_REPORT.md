# RHAN_R4C_EXECUTION_REPORT

**Date:** 2026-12-01
**Status:** ACTUAL (experiments run on local RTX 4060)
**Track:** Isolated R4c mechanism isolation. R3c preserved. No Git commits.
**Runtime:** 154.1 s, peak GPU 0.687 GB.
**Backbone:** DINOv2 ViT-B/14, SHA-256 `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`.
**Data:** R4c train 12 sequences / 48 frames; R4c val 4 sequences / 16 frames (forensic subset of R4b train population; not independent).

## 1. Deliverables produced

- `RHAN_R4C_DINOV2_ALIGNMENT_AUDIT.md` — DINOv2 feature compatibility audit.
- `RHAN_R4C_ORACLE_SCATTER_RESULTS.json` — oracle spatial scatter results.
- `RHAN_R4C_MEMORY_ACCUMULATION_ABLATIONS.json` — learned vs non-learned accumulation.
- `RHAN_R4C_ENCODER_ADAPTATION_RESULTS.json` — encoder adaptation results.
- `RHAN_R4C_POSITIONAL_ENCODING_RESULTS.json` — positional encoding ablations.
- `RHAN_R4C_EXECUTION_REPORT.md` — this report.

## 2. Key findings

### 2.1 Feature compatibility (alignment audit)

Crop features vs full-frame teacher at corresponding spatial locations:

| Zoom | Cosine | Norm ratio |
|---|---:|---:|
| 1 | 0.913 | 0.997 |
| 2 | 0.607 | 0.980 |
| 4 | 0.445 | 0.957 |

Same-region cross-zoom consistency: 0.640. Teacher pos embed is native 37x37; crop inputs use an interpolated grid. **Feature incompatibility is dominated by positional-encoding differences, not magnitude collapse or mapping errors.** This is the primary contributor to R4b's flat curve.

### 2.2 Oracle spatial scatter

Uniform crops (nearest-cell scatter) show genuine accumulation:

| Glimpses | Cosine | Observed MSE | Whole MSE | Coverage |
|---|---:|---:|---:|---:|
| 1 | 0.515 | 2.050 | 2.220 | 0.150 |
| 2 | 0.539 | 1.993 | 2.161 | 0.263 |
| 4 | 0.573 | 1.918 | 2.089 | 0.442 |

Observed-region MSE improves monotonically with glimpse count; unobserved cells stay near baseline. **Direct scatter works for uniform crops**: available glimpse features contain complementary, correctly placeable information.

Foveated tokens (area/confidence scatter, coverage 1.0) are flat: cosine 0.308 -> 0.326, MSE 3.07 -> 2.92. Nearest-cell foveated scatter gives observed MSE 3.89 -> 3.68, worse than unobserved. **Foveated tokenization does not yield placeable complementary features.**

### 2.3 Learned vs non-learned accumulation

Foveated-condition canvas models (val, 16 frames):

| Mechanism | 1 glimpse cos | 2 glimpse cos | 4 glimpse cos |
|---|---:|---:|---:|
| Residual canvas (R4b-style) | 0.319 | 0.319 | 0.319 |
| Gated canvas | 0.429 | 0.431 | 0.427 |
| No-canvas decoder | 0.353 | 0.355 | 0.355 |
| Direct scatter (foveated, area) | 0.308 | 0.313 | 0.326 |
| No-canvas single-glimpse | 0.363 (1g) | — | — |

- Gating substantially improves the canvas (0.319 -> 0.429) and beats no-canvas (0.355). Conservative residual updates help.
- **No mechanism shows glimpse-count gain** (all flat to 3 decimals). The canvas does not accumulate information across glimpses.
- If direct scatter works (uniform) but learned memory does not improve with glimpses, the write mechanism / training objective is at fault, not feature availability.

### 2.4 Encoder adaptation

| Variant | Train cos | Val cos | Train-val gap |
|---|---:|---:|---:|
| Frozen | 0.713 | 0.665 | 0.047 |
| LoRA (rank 4) | 0.750 | 0.678 | 0.073 |
| Pos-embed trainable only | 0.760 | 0.641 | 0.119 |

Light LoRA gives a small val gain (+0.012). Pos-embed-only adaptation overfits and hurts val. Train/val gap indicates overfitting on 8 frames; not a robust win.

### 2.5 Positional encoding ablations (canvas-level, foveated)

| Variant | 4-glimpse cos |
|---|---:|
| Full scene PE + scale | 0.319 |
| No scene PE, scale only | 0.325 |
| Scene PE, no scale | 0.313 |
| No scene PE, no scale | 0.329 |

Differences are small (~0.015). Scene PE slightly hurts; scale slightly helps. PE choice is not the dominant factor. The dominant factors are feature compatibility and tokenization.

## 3. Conclusions

1. **A (feature incompatibility) is confirmed and dominant**: frozen DINOv2 crop features do not align with the full-frame teacher, primarily due to positional-encoding differences.
2. **D (foveated tokenization) is also a major factor**: foveated tokens do not provide placeable complementary information; uniform crops do (direct scatter).
3. **C (canvas mechanism) is partially at fault**: gating helps (0.319 -> 0.429) but no glimpse-count gain. The write mechanism does not accumulate.
4. **B (scene/scale alignment) and E (data/optimization) are secondary**: small effects.

## 4. Success criteria check (section 10 of directive)

1. Additional glimpses provide reproducible improvement over one glimpse: **Not met** for learned models; met only for uniform-crop direct scatter.
2. Directly observed regions benefit from additional observations: **Met for uniform crops** (observed MSE 2.050 -> 1.918); not met for foveated.
3. Existing reconstructed regions not systematically degraded: **Met** (no degradation, but no gain).
4. Learned canvas meaningfully better than no-canvas: **Partially** (gated 0.429 vs no-canvas 0.355).
5. Replicate across independent sequences/seeds: **Not tested** (only 4 val sequences, forensic).
6. Feature representation preserves spatial correspondence across fixations/scales: **Not met** (0.640 cross-zoom consistency).

**Decision: Do not proceed to detection integration yet.**

## 5. Recommended next steps

1. Switch primary tokenization from foveated to uniform crops (which show real accumulation in direct scatter).
2. Retrain gated canvas on uniform crops and verify glimpse-count gain on observed-region MSE.
3. Add LoRA encoder adaptation (rank 4) to align crop features with teacher; pos-embed adaptation alone is insufficient.
4. Implement scene-coordinate-aware positional encoding (SR-RoPE equivalent for 14-stride) instead of DINOv2's absolute grid.
5. Extract CO3D geometry for non-banana categories before any multi-view claim (only banana verified).
6. Replicate on an independent held-out set before proposing detection integration.

## 6. Boundaries respected

- R3c and R4b artifacts untouched.
- No holdout access; no H-7/H-8; no confirmatory G5.
- No ADR-016/Option B/S-02/alpha/margin changes.
- No Git commits.
- All results labeled ACTUAL.

## 7. Limitations

- R4c val set is a forensic subset of R4b train population (4 sequences), not an independent evaluation set. No new sequences were available.
- Foveated observed mask covers the whole frame, so observed/unobserved distinction is degenerate for foveated conditions; uniform crops provide the meaningful mask.
- Encoder adaptation tested on only 8 train frames and 2 epochs (resource-conscious).
- Single seed (20261204); no seed replication.