# MULMON_ARCHITECTURE_ANALYSIS

## Forward data flow

1. Stack multi-view images and viewpoint vectors.
2. Encode viewpoints into view codes.
3. Initialize slot latent parameters from `lmbda0`.
4. For each observation view:
   - Run `_iterative_inference` with 5 refinement iterations.
   - Update slot latents.
   - Accumulate observation evidence.
5. For each query view:
   - Sample slot latents.
   - Project with query view code.
   - Decode RGB and segmentation.

## Mathematical summary

- Slot prior: Gaussian with mean/logvar from `lmbda`.
- Decoder: spatial broadcast decoder outputs per-slot RGB and logits.
- Mixture: softmax over slot logits gives per-pixel mixing weights.
- Reconstruction likelihood: Gaussian pixel likelihood weighted by slot masks.
- KL: divergence between current slot posterior and previous slot posterior.
- Refinement: LSTM-based delta update to `lmbda` using image-space gradients and leave-one-out likelihoods.

## Central mechanism findings

- Observations are incorporated sequentially, not by replacing the entire state.
- State is an object-slot latent distribution.
- Novel-view prediction forces integration across observations because query rendering uses accumulated slot state.
- Correspondence is implicit through slot persistence and mixture likelihood, not an explicit tracker.

## Limitations relevant to RHAN

- No explicit uncertainty calibration.
- No provenance-preserving evidence ledger.
- No conflict preservation or redundancy estimation.
- No object-state update semantics beyond latent refinement.
- Evaluation is reconstruction/segmentation, not recognition.