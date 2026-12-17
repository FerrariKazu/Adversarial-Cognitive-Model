# MULMON_M3A_CONFLICT_ANALYSIS

## Experiment

- 50 scenes, distinct 5 views.
- Injected conflicts on observation index 4:
  - unrelated_scene: replace image/viewpoint with another scene's observation.
  - wrong_viewpoint: keep image, permute viewpoint metadata.
  - appearance_alter: alter observation appearance (color shift).
- Measured: reconstruction residual (surprise), final state deviation from clean, held-out query RMSE delta.

## Results (means over 50 scenes)

| Condition | Residual delta | State deviation | Query RMSE delta |
|---|---:|---:|---:|
| unrelated_scene | +0.00170 | 11.19 | +0.0336 |
| wrong_viewpoint | +0.00365 | 28.66 | +0.1079 |
| appearance_alter | +0.00732 | 30.32 | +0.0921 |

## Findings

- All injected conflicts cause large state deviations and degrade query reconstruction, so the conflicts do affect inference.
- Reconstruction residual (surprise) increases only modestly; MulMON does not exhibit a strong, easily thresholdable surprise signal for injected conflicts.
- Wrong viewpoint metadata produces the largest state deviation and query degradation, indicating strong sensitivity to viewpoint conditioning.
- Appearance alteration also strongly degrades query performance.
- Unrelated-scene injection is less destructive than viewpoint/appearance conflicts but still measurable.

## Limitations

- CLEVR-MV scenes are normally consistent; conflicts are synthetic anomalies.
- Reconstruction surprise alone cannot reliably distinguish injected conflicts from ordinary corruption or novel views.
- Exact semantic contradiction detection is not demonstrated.
- Corrupted segmentation was not injected as an input (segmentation is an output); its effect would appear in mIoU, not in state deviation.

## Conclusion

MulMON shows state deviation and query degradation under injected conflicts, but does not provide a reliable conflict-detection signal based solely on reconstruction surprise. Report this as insufficient for general semantic contradiction detection.
