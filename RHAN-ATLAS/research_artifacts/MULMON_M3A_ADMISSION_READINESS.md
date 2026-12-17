# MULMON_M3A_ADMISSION_READINESS

## Four decisions for a future controller (not implemented here)

1. Retain incoming evidence record: ALWAYS yes. The ledger preserves every receipt regardless of processing status. Validated by M2 invariance and ledger design.

2. Contains likely new information:
   - Best available signals: reconstruction residual and NLL (r=0.88 with query error; AUROC 1.0 for tested corruptions).
   - Input quality metrics distinguish damage types but do not establish novelty; a novel clean view can have high residual.
   - No validated semantic redundancy/novelty estimator exists. Camera-metadata viewpoint diversity is a weak proxy.

3. Should recurrent state process the observation:
   - M2 shows exact-duplicate suppression harms repeated-view performance (RMSE +0.01483), so low novelty must not imply rejection.
   - Processing is justified when residual/NLL indicates information or when refinement gain is expected.
   - No admission controller implemented in this phase.

4. Additional refinement computation justified:
   - M2 shows repeated processing improves inference even without new visual information.
   - Marginal gains diminish after first views (causal attribution: step4 RMSE delta 0.0010).
   - Refinement count should be controlled and measured separately from information acquisition.

## Validated signals for a later controller

- Strong: reconstruction residual, NLL.
- Moderate: posterior variance, input contrast/brightness.
- Weak/conditional: segmentation entropy (occlusion only), input blur metric (blur only).
- Not validated: predictive variance across latent samples (not computed), calibrated uncertainty, semantic novelty/redundancy, contradiction detection.

## Not ready

- No admission controller should be implemented until semantic redundancy/complementarity and contradiction diagnostics are stronger.
- Do not combine signals into a scalar confidence score.
