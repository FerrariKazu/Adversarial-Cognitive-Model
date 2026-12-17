# RHAN_M4B_REDUNDANCY_ANALYSIS

## Operational definition

An observation is operationally redundant when it produces negligible additional held-out task benefit relative to a matched computation control. Visual similarity alone does not establish redundancy.

## Result

On 20 exposed CLEVR-Aug scenes, marginal held-out query RMSE improvement:

| Candidate | Mean improvement | 95% CI | Mean mIoU improvement |
|---|---:|---|---:|
| Familiar (exact duplicate) | 0.00270 | [0.00103, 0.00469] | 0.0131 |
| Repeated observation control | 0.00270 | [0.00103, 0.00469] | not separately reported |
| Near-duplicate | 0.00558 | [0.00326, 0.00822] | 0.0279 |
| Novel | 0.00498 | [0.00274, 0.00756] | 0.0236 |

Baseline prior-only query RMSE was 0.04796.

## Interpretation

- Exact duplicate observations provide the smallest benefit. Their improvement matches the repeated-observation control, indicating that most of their benefit is computational refinement rather than new visual information.
- Near-duplicate and novel observations provide roughly twice the improvement of duplicates.
- Therefore, redundancy is measurable: duplicate/near-duplicate observations are not worthless, but they are less task-valuable than more separated views.
- Redundancy is not binary. Even exact duplicates improve query RMSE slightly via additional recurrent refinement.

## Region-level result

Poorly reconstructed regions (top quartile base patch error) improve more than well-supported regions:

| Candidate | Poor-region RMSE improvement | Well-supported region change |
|---|---:|---:|
| Familiar | 0.00466 | 0.00015 |
| Near-duplicate | 0.01025 | 0.00018 |
| Novel | 0.00918 | 0.00015 |

All candidates leave already well-supported regions essentially unchanged.

## Limitations

- 20 exposed scenes only; no independent confirmation.
- Familiar candidate is an exact duplicate of prior view 0, so it is also the repeated control.
- No semantic object correspondence beyond evaluation-time Hungarian matching.
