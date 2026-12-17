# MULMON_M3B_FINAL_DECISION

## Primary status

`PARTIALLY_SEPARATED`

## Capability report

- Quality vs novelty: PARTIALLY SEPARATED. Reconstruction residual/NELBO detect corruption (AUROC ~0.98) with low false-positive rate on clean novel views (0.06-0.08). Novelty measures (camera separation, image/patch differences) cleanly distinguish viewpoint novelty but are not quality detectors. Posterior variance and most input metrics remain weak.
- Novelty/complementarity: MEASURABLE (viewpoint-level). Novel views yield larger held-out RMSE improvement (+0.00746) than near-duplicates (+0.00616) or exact duplicates (+0.00325). Semantic complementarity beyond viewpoint diversity not established.
- Computation vs information: OPERATIONALLY DISTINGUISHED. Repeated processing improves RMSE (+0.00325) even without new visual information; distinct views improve more. No native no-image refinement control exists, so causal isolation is incomplete.
- Slot analysis: First-observation dominance is an initialization effect (3.37x state change ratio), not view-specific. Slot changes are balanced; stable slot identity not established.
- Admission readiness: NOT READY. Reconstruction signals can support future processing decisions, but novelty and contradiction detection remain insufficient for controller design.

## Justification

On 50 CLEVR-MV test scenes (500 factorial samples) and 30 scenes for slot analysis, quality and novelty are partially separated: reconstruction-based signals identify damaged evidence without heavily flagging clean novel viewpoints, while viewpoint-novelty measures are distinct and predictive of greater task benefit. Repeated processing provides smaller gains than new views, distinguishing computation from information operationally. The absence of a pure refinement-only control and of semantic-level complementarity prevents a stronger claim.

## Claim boundaries

- No neural training performed.
- No MulMON weights/objectives changed.
- No canonical RHAN architecture/ADR changes.
- No M1/M2/M3-A artifacts modified.
- Results are exploratory development evidence on previously exposed CLEVR-MV test scenes; no independent validation or generalization claimed.
- No admission controller implemented.
