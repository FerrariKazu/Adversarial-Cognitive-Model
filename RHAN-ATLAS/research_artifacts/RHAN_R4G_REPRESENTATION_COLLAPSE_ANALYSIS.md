# RHAN_R4G_REPRESENTATION_COLLAPSE_ANALYSIS

## Objective and implementation

- B2: `align = jepa_loss(predictor, z_a, z_b) + 0.5 * sigreg(zs)`, where views are two random valid views of the same frame.
- B3: same plus `instance_loss` weight 1.0.
- B4: host/donor original vs composite alignment, transfer identity loss, 0.5 SIGReg; no instance loss code path despite InstanceModel.

SIGReg implementation: center z, random unit projections, standardize by std, Epps-Pouley characteristic-function statistic with Gaussian weights over t in [-3,3], 17 points, 256 projections. It is a genuine characteristic-function anti-collapse term, not a variance proxy.

## Recomputed diagnostics (independent, multi-view frame representation)

| Variant | seeds | effective rank | mean var | min var | top1 fraction | top5 fraction |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 1 | 34.10 | 0.00097 | 0.000006 | 0.139 | 0.465 |
| B2 | 3 | 5.04, 5.69, 5.49 | 0.00364-0.00373 | 0.000256-0.000530 | 0.344-0.369 | 0.901-0.952 |
| B3 | 3 | 4.79, 5.41, 5.46 | 0.00374-0.00380 | 0.000291-0.000474 | 0.350-0.370 | 0.926-0.956 |
| B4 | 3 | 19.06, 21.63, 19.79 | 0.00328-0.00363 | 0.000936-0.001505 | 0.151-0.173 | 0.518-0.572 |

## Loss magnitudes

B2/B3 final epoch: alignment ~0.0001-0.0004; SIGReg ~0.0010-0.0019; B3 instance ~0.0085-0.0106. SIGReg is an order of magnitude larger than alignment at convergence, yet B2/B3 still collapse. This suggests the alignment objective plus architecture can satisfy SIGReg with a low-rank solution; the anti-collapse pressure is not sufficient or is not targeting the right geometry.

B4 final epoch: alignment ~0.008; SIGReg ~0.017-0.018; transfer ~0.097-0.139. The transfer objective requires instance discrimination between host and donor, which spreads representations and raises rank to ~20.

## Interpretation

- B2/B3 collapse is most directly evidenced by low effective rank and concentrated top-5 spectrum (~90-96%).
- The likely contributing factor is strong alignment pressure relative to the diversity of the batch: 49 steps/epoch, 16 objects, two views of the same frame, and a 256-dim aggregator. SIGReg at weight 0.5 does not prevent a low-rank equilibrium.
- B3 instance binding adds discrimination pressure but does not improve rank; instance loss remains nonzero and does not counteract collapse.
- B4 avoids collapse because copy-paste creates genuinely different instance combinations and the transfer loss requires distinguishing original from composite.
- B4's lower semantic probe (0.8345 vs B2 0.9275) suggests the transfer objective trades category information for instance discrimination.

## Caveats

- `mean_pairwise_cosine` is computed after centering in `collapse_diagnostics`; it is approximately -1/(N-1) and should not be reported as independent evidence.
- Frozen-backbone adaptation differs from LeJEPA's jointly trained ViT; collapse may be partly an adaptation artifact.
- No gradient logs exist, so causal attribution to individual loss terms is inferential, not measured.
