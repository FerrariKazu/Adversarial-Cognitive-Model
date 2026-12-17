# MULMON_M1_RESOURCE_REPORT

## Model

- Architecture: MulMON.
- Parameters: 471,671 (all trainable in the loaded checkpoint).
- Latent slots: 7, latent dimension 16, view dimension 3.
- Inner refinement iterations per observation: 5.

## Runtime benchmark (NVIDIA GeForce RTX 4060, batch size 1)

| Condition | Mean scene time | Per observation | Per query view | Peak GPU memory |
|---|---:|---:|---:|---:|
| 1 view | 0.0763 s | 0.0763 s | 0.0153 s | 155.4 MB |
| 5 distinct views | 0.3253 s | 0.0651 s | 0.0651 s | 508.5 MB |
| 5 repeated views | 0.3336 s | 0.0667 s | 0.0667 s | 508.5 MB |

## Full M1 evaluation

- 200 scenes × 17 condition evaluations.
- Total runtime: 335.5 s (≈5.6 minutes).
- System RAM: 8.33 GB total, 4.84 GB available during benchmark.

## Feasibility assessment

The RTX 4060 setup comfortably supports the evaluated controlled conditions and can support subsequent controlled RHAN evidence-memory ablations at the same 64×64, 7-slot scale. Memory headroom remains large (peak 508.5 MB of 8 GB+). Larger ablations should retain batch size 1-4 and avoid increasing MC samples or resolution without new measurement.

## Resource limitations

- Runtime scales linearly with observation count and inner iterations.
- The model requires gradient-enabled inference for refinement, so memory is higher than pure forward evaluation.
- Query reconstruction is stochastic; deterministic comparison requires fixed RNG state.
