# MULMON_M3B_INFORMATION_NOVELTY

## Novelty measures

On 50 scenes, familiar candidate is an exact duplicate of a prior view (camera separation 0, image MSE 0, mask IoU 1.0). Novel candidate is the view maximally separated from prior views (mean camera separation 1.90, image MSE 0.0148, mask IoU 0.123, patch difference 0.0658).

## Viewpoint vs semantic novelty

- Camera separation and image/patch/mask differences clearly distinguish familiar from novel viewpoints.
- A different camera angle is only potentially complementary; usefulness must be measured by held-out prediction improvement.
- Viewpoint difference is not equated with semantic novelty in this report.

## Counterfactual held-out improvement

- Familiar clean (exact duplicate): marginal RMSE improvement +0.00325.
- Near-duplicate clean: +0.00616.
- Novel clean: +0.00746.
- Baseline prior RMSE: 0.05329.

Thus novel views provide larger marginal benefit than familiar/duplicate views, but even exact duplicates provide small benefit via additional refinement. Viewpoint novelty translates into greater task benefit here, but this is CLEVR-MV-specific and exploratory.

## Cases where adding an observation worsens prediction

- Corrupted familiar views often worsen query RMSE (e.g., familiar brightness/contrast -0.0638 marginal, occlusion -0.1744).
- Corrupted novel views worsen more (novel brightness/contrast -0.1809, occlusion -0.1413).
- Scene-level variation exists; per-scene margins are stored in `MULMON_M3B_FACTORIAL_RESULTS.json`.

## Conclusion

Novelty is measurable via camera separation and image/patch/object-region differences. Novel views are more complementary than duplicates. However, semantic complementarity beyond viewpoint diversity is not established because cross-view object correspondence is handled only at evaluation time.
