# MULMON_M2_RESOURCE_REPORT

## Model

- Parameters: 471,671.
- Latent slots: 7, latent dimension 16, view dimension 3.
- Inner refinement iterations per observation: 5.

## M2 evaluation scale

- 200 scenes × 5 episodes × 2 policies = 2000 episode-runs.
- Total runtime: ≈ 550 s (≈9.2 minutes) for full M2 eval (passive + suppress).
- Peak GPU memory: ≈ 508.5 MB (same as M1, batch size 1).
- System RAM: sufficient (8.33 GB total).

## Ledger overhead

- Records: 2500 per 100-scene policy chunk (5 episodes × 5 obs × 100 scenes).
- State store: 7×32 float tensors per record reference; serialized state store ≈ few MB per chunk.
- Ledger serialization (JSON + .pt): fast (<1 s per chunk).

## Replay cost

- Invariance check: 10 scenes × 2 episodes in ≈ 1 s? (run with model; dominated by inference). State restoration from store is O(1) per ref.

## Feasibility

The RTX 4060 setup supports M2 ablations comfortably. Ledger and duplicate detection add negligible overhead relative to model inference.
