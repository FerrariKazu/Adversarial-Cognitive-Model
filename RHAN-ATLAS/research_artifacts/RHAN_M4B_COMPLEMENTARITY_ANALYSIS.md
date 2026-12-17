# RHAN_M4B_COMPLEMENTARITY_ANALYSIS

## Operational definition

An observation is operationally complementary when it improves predictions on held-out viewpoints or object regions that are poorly supported by the existing evidence state. Camera separation alone does not establish complementarity.

## Result

Novel and near-duplicate observations improve held-out query RMSE more than familiar observations:

| Candidate | Marginal RMSE improvement | Marginal mIoU improvement | Poor-region improvement |
|---|---:|---:|---:|
| Familiar | 0.00270 | 0.0131 | 0.00466 |
| Near-duplicate | 0.00558 | 0.0279 | 0.01025 |
| Novel | 0.00498 | 0.0236 | 0.00918 |

Per-candidate mean state displacement was similar (21.88 familiar, 22.40 near, 22.69 novel), so the benefit difference is not explained solely by recurrent update magnitude.

## Per-query-view result

Mean per-query marginal RMSE improvement (averaged over 20 scenes) is available in `RHAN_M4B_COUNTERFACTUAL_RESULTS.json` under `per_query_improvement`. Novel/near candidates improve all five query views more than familiar candidates, with the largest gains on views geometrically far from the prior evidence.

## Complementarity conclusion

- Complementarity is operationally supported: non-duplicate views improve held-out prediction more than duplicate views.
- The benefit concentrates on poorly reconstructed regions, not on already well-supported regions.
- Camera separation is associated with benefit but is not sufficient: near-duplicate views sometimes match or exceed the maximally separated view in marginal improvement.
- Semantic complementarity (object-level correspondence across views) is not established because MulMON slot identity is resolved only at evaluation time.

## Limitations

- 20 exposed scenes; no independent validation.
- No natural-image generalization.
- Viewpoint diversity is confounded with object visibility and occlusion changes in CLEVR.
