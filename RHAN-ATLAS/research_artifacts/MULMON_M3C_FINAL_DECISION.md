# MULMON_M3C_FINAL_DECISION

## Primary decision: PARTIAL_SIGNAL_TRANSFER

M3-B's PARTIALLY_SEPARATED conclusion transfers to CLEVR-Aug with modest degradation: quality signals (residual, NELBO) remain strong but slightly lower AUROC; novelty and recurrent-computation findings replicate; complementarity remains operational (novel > familiar improvement).

## Separate assessments

- Quality: Reconstruction residual (AUROC 0.922) and NELBO (0.933) transfer strongly; posterior variance moderate (0.613). Clean novel viewpoints distinguishable from corruption (FPR 0.027/0.053).
- Novelty: Novel clean views yield larger held-out RMSE improvement (0.0097) than familiar (0.0045) and repeated (0.0045), replicating M3-B. Novelty predicts contribution.
- Complementarity: Operationally supported via held-out improvement; not inferred from camera angle/cosine alone.
- Recurrent computation: First-step state change ~3.3x subsequent steps replicates; repeated refinement not interchangeable with new information.

## Carry-forward

- Residual + NELBO as quality signals.
- Novelty (held-out improvement) as contribution predictor.
- Recurrent state-change as computation benefit indicator.
- A deterministic evidence-assessment layer is justified (signals transfer).

## Limitations

- Released dataset differs from paper version (3000/628 vs 2434/500).
- 128 test scenes unused; 500 of 628 reserved.
- No natural-image generalization.
- 128x128 not supported (checkpoint is 64x64).