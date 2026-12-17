# RHAN-ATLAS R4f-C1 — Forensic Closure Report

## Outcome

R4f-C remains **NO_CANDIDATE**. Replication remains sealed. No Git commits were made.

## Findings by claim

1. Evidence retention — **Supported.** C3 first-glimpse footprint MSE ratios are < 1.05 for all arms (E ≈ 0.95). The memory retains first-glimpse information.

2. Multi-glimpse reconstruction improvement — **Supported.** C1 paired 1→4 glimpse MSE improvement has LCB95 > 0 in all three seeds for A, B, D, and E. This is a real, statistically supported improvement.

3. Learned retrieval beyond geometric heuristics — **Not supported as preregistered.** Learned top-1 retrieval = 0.834 (mean over seeds), below the coverage-frequency baseline (1.0) and the location-only baseline (0.939). The coverage-frequency baseline is an oracle-like diagnostic constructed from the masks that define correctness and is not a fair learned-retrieval comparator. The retrieval task, as labeled, is largely solvable by geometry, so it does not demonstrate learned content-dependent retrieval.

4. Added value over no-canvas processing — **Not supported.** E MSE4 is worse than B MSE4 in all three seeds (1.8723/1.8629/1.8476 vs 1.8493/1.8591/1.8418). D is also worse than B.

5. Practical resource feasibility — **Not supported.** E training takes 33.31–35.52 min/run (limit 15 min); D 16.11–18.27 min/run; B seed 20261205 takes 21.20 min/run. E is ~3.2× slower per frame than B (141.7 ms vs 44.6 ms).

## What passed and what did not

C1, C3, C5, and C7 passed, but that does not establish architecture success because C2, C4, and C8 failed. Conversely, C2, C4, and C8 failures do not imply every aspect of evidence memory is unsuccessful: multi-glimpse improvement and evidence retention are supported.

## Population and metric integrity

- Metadata discrepancy (92 vs 46 model-selection sequences) is confined to reporting; exposure was 46 sequences / 368 frames.
- Training metadata `frames_per_sequence = 4` is wrong; actual is 8; 150 sequences × 8 = 1200 frames, matching `train_frames`.
- All 9 checkpoint hashes match inventory.
- All aggregate metrics reproduce exactly from per-sequence outputs.

## Recommended next steps (decision, not implementation)

- Reconsider whether evidence memory should be evaluated against no-canvas on MSE at all, or whether the supported claims (retention, multi-glimpse improvement) justify a reduced, non-retrieval claim.
- Redesign retrieval labels and baselines so the task measures learned content-dependent retrieval rather than geometric coverage; remove or reclassify the oracle coverage-frequency baseline.
- Optimize E (and B) training time before any further candidate attempt; target ≤15 min/run.
- Do not open sealed replication until a candidate qualifies.
