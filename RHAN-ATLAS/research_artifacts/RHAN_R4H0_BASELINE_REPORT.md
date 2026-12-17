# R4h0 Baseline Results (Development Data Only)

## Setup
- Partition: train (development only).
- Sequences: 96 with 8 cached frames.
- Queries: 96 per budget (last frame).
- Candidates: same-category sequences.
- Budgets: 1, 2, 4, 7 evidence frames.
- Bootstrap: 10,000 sequence-level resamples.

## mAP

| Method | Budget 1 | Budget 2 | Budget 4 | Budget 7 |
|---|---:|---:|---:|---:|
| A_single | 0.9750 | 0.9750 | 0.9750 | 0.9750 |
| B_mean | 0.9750 | 0.9854 | 0.9878 | 1.0000 |
| C_best_individual | 0.9750 | 0.9948 | 0.9948 | 0.9948 |
| D_max_similarity | 0.9750 | 0.9948 | 0.9948 | 0.9948 |
| E_patch | 0.9355 | 0.9381 | 0.9485 | 0.9581 |
| F_evidence_memory | 0.9750 | 0.9948 | 0.9948 | 0.9948 |

## Recall@1 (Budget 7)
- A_single: 0.958
- B_mean: 1.000
- C_best_individual: 0.990
- D_max_similarity: 0.990
- E_patch: 0.938
- F_evidence_memory: 0.990

## Paired differences versus A_single (mAP)
- Budget 2: C/D/F +0.0198 (CI 0.0000 to 0.0448); B +0.0104 (CI 0.0000 to 0.0260); E -0.0369 (CI -0.0836 to 0.0082).
- Budget 4: C/D/F +0.0198 (CI 0.0000 to 0.0448); B +0.0128 (CI -0.0104 to 0.0368); E -0.0265 (CI -0.0685 to 0.0150).
- Budget 7: B +0.0250 (CI 0.0052 to 0.0542); C/D/F +0.0198 (CI 0.0000 to 0.0448); E -0.0169 (CI -0.0572 to 0.0221).

## Diagnostics
- Sequences: 96.
- Median frame span: 201 frames.
- Mean novelty: 0.0585; median novelty: 0.0413.
- Mean redundancy: 0.9121; median redundancy: 0.9304.
- Query patch coverage (fraction > 0.5): 0.9968.
- Query patch mean max cosine: 0.9039.

## Interpretation
Multiple baselines show measurable incremental benefit over single-observation retrieval. Evidence frames are highly redundant, leaving limited headroom. Patch-level matching underperforms global vectors on this development split.
