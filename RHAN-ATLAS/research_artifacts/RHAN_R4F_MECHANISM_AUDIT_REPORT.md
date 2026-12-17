# RHAN-ATLAS — R4f-A mechanism audit

Generated: 2026-12-02T15:37:54.278256+00:00

Purpose: determine why the no-canvas decoder outperformed the canvas variants
in R4e-B, using verified implementation facts before designing any new memory.

## 1. Verified implementation facts

- **VF-1** (direct spatial scatter): Deterministic, zero parameters: per-glimpse patch tokens are splatted into a 37x37 grid by scene coordinate, confidence-weighted (token L2 norm), nearest cell; observed cells average accumulated tokens/weights; unobserved cells keep the fill (standardized training mean).  _source: scatter_reconstruct()_
- **VF-2** (no-canvas decoder retains individual tokens): NoCanvasModel concatenates ALL glimpse tokens from all glimpses into one sequence (torch.cat then unsqueeze) and lets grid queries cross-attend to the full pooled set in a single pass. It does not compress observations into a recurrent state.  _source: NoCanvasModel.forward_glimpses_
- **VF-3** (canvas compresses into a fixed grid): CanvasModel keeps a single canvas of shape (37*37, 128). Each glimpse reads from and writes to this same canvas; the canvas is the only persistent state. Information from earlier glimpses must survive in these 1369*128 scalars.  _source: CanvasModel.forward_glimpses_
- **VF-4** (in-place overwrite risk): Canvas write is additive in place (canvas = canvas + written, or canvas = canvas + gate*written) followed by RMSNorm. Later glimpses' writes and the normalization can overwrite or distort earlier evidence; there is no separate evidence store.  _source: CanvasModel.forward_glimpses_
- **VF-5** (sequential gradient flow): Canvas updates are sequential: glimpse t's gradient must flow back through glimpses 1..t-1. The gate (D) is sigmoid with bias -2.0 (initial gate ~0.12), further attenuating writes and their gradients.  _source: CanvasModel.forward_glimpses; gate_proj bias init_
- **VF-6** (training exposure differs): B_no_canvas is trained with a separate forward pass per glimpse count (1,2,3,4) and 4 distinct losses. C/D are trained from a single forward pass returning all intermediate states. This is a real training-exposure asymmetry, not a matched one.  _source: train_run(): losses construction for B vs C/D_
- **VF-7** (attention block counts): No-canvas uses 2 attention blocks (cross + self). Canvas uses 3 (read + self + write) per glimpse, repeated per glimpse. Canvas has more compute per observation but a recurrent bottleneck.  _source: model class definitions_
- **VF-8** (parameter counts): Trainable parameters: A=0, B=505216, C=571264, D=604160. Differences are ~20%, unlikely to explain the performance gap alone.  _source: counted from build_model()_
- **VF-9** (objective): All learned arms optimize mean squared error against frozen DINOv2 ViT-B/14 teacher features at 1/2/4 glimpses. The objective rewards reconstruction similarity; it does not explicitly reward evidence retention, provenance, or non-overwrite.  _source: train_run(); standardized_target/output_
- **VF-10** (C3 degeneracy): previously_observed mask = union of glimpses 0..n-2. At n=1 this mask is empty, so previously_observed_mse is NaN (squared[mask].mean() on empty -> nan). Hence C3 (prev MSE at 4 <= 1.05 x prev MSE at 1) is undefined and evaluates False for every candidate. This is a criterion/metric degeneracy, not a model result.  _source: region_metrics()_
- **VF-11** (gate statistics): D gate mean 0.103 (min 0.006, max 0.422): the gate is mostly closed, so writes are heavily attenuated. State drift D=127 vs C=168 (C drifts more).  _source: RHAN_R4E_B_MEMORY_DIAGNOSTICS.json_
- **VF-12** (gradient norms): Mean grad norm: B=0.34, C=71.5, D=0.43. C has ~200x larger gradient norms, indicating optimization instability in the additive (ungated) canvas.  _source: RHAN_R4E_B_MEMORY_DIAGNOSTICS.json_
- **VF-13** (performance on model-selection data): Whole-grid MSE at 4 glimpses: A=2.143, B=1.831, C=2.326 (mean), D=1.939 (mean). Cosine at 4: A=0.516, B=0.609, C=0.446, D=0.587. D improves 1->4 (1.997->1.939) but stays above B.  _source: RHAN_R4E_B_MODEL_COMPARISON.json_

## 2. Hypotheses (not yet verified)

- **H-1**: No-canvas wins because it retains individual glimpse tokens instead of compressing them into a fixed-size recurrent state; cross-attention over the full token set preserves spatial detail.  Support: VF-2, VF-3, VF-13. Status: plausible, consistent with results.
- **H-2**: Canvas writes overwrite earlier evidence: in-place additive updates plus RMSNorm destroy or distort previously stored features.  Support: VF-4, VF-11, C3 failure (prev-region MSE degrades). Status: plausible; C's large drift and B beating D support it.
- **H-3**: Sequential writes cause vanishing/attenuated gradients, especially with the mostly-closed gate.  Support: VF-5, VF-11, VF-12. Status: plausible for D (gate ~0.10); C shows the opposite (exploding gradients), so gradient magnitude alone does not explain the gap.
- **H-4**: Training-exposure asymmetry (B uses 4 separate forwards; C/D use one pass with intermediate states) gives B cleaner gradients and better calibration.  Support: VF-6. Status: unverified; must be controlled in R4f by matched training.
- **H-5**: The MSE reconstruction objective does not reward evidence preservation, so a model that pools tokens (B) can score well without maintaining a persistent, retrievable memory.  Support: VF-9, and the R4e-B negative result. Status: plausible; motivates R4f's evidence-retention and retrieval metrics.
- **H-6**: Canvas capacity (1369x128) is not the bottleneck; the bottleneck is the write/retrieval mechanism, not storage size.  Support: VF-8 (similar param counts), VF-13. Status: hypothesis; R4f should test bounded evidence buffers.

## 3. C3 failure reason

C3 fails for two reasons: (a) metric degeneracy at n=1 (empty previous mask -> NaN), and (b) even where defined, the canvas's previously-observed-region MSE does not stay within 5% of its 1-glimpse value, indicating that later writes degrade earlier evidence.

## 4. Most plausible failure mechanisms

- compression of all observations into one fixed-size canvas (VF-2, VF-3, H-1)
- in-place overwrite of earlier evidence by later writes (VF-4, H-2)
- reconstruction objective does not reward retention (VF-9, H-5)

## 5. Training-exposure asymmetry to control in R4f

VF-6

## 6. Recommendations for R4f-B

- retain individual evidence records (append-only) rather than overwrite a canvas
- learned retrieval over the evidence set, not a single state
- matched training exposure across all arms
- add evidence-retention and retrieval metrics beyond reconstruction MSE
- report provenance preservation and contradiction handling

## 7. Boundaries

- No new architecture introduced by this audit.
- R3c, ADR-016, Option B, S-02/S-09, G5 margin/alpha untouched.
- Detector not modified; no Git commits.

