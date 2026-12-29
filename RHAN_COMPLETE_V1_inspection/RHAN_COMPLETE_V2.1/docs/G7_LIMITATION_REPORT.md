# G7 limitation report — active perception (2.x research preview)

Status: **documented limitation shipped in the 2.x preview.** No gate threshold was changed and no development episode was retuned. This report re-derives the verdicts from the saved latent-planner arm report without recomputing the arm.

## 1. What G7 compares

G7 judges the active-perception policy (W5). The preregistered criteria (`configs/prereg/gate_thresholds_v2.json`) are:

| Criterion | Direction | Threshold | Meaning |
|---|---|---|---|
| `paired_nll_vs_random` | `<=` | -0.01 | world-model/latent planner NLL minus random at equal budget |
| `paired_nll_vs_greedy_ig` | `<=` | -0.005 | planner NLL minus greedy information gain at equal budget |
| `information_per_observation_gain` | `>=` | 0.000 | entropy reduction per observation versus the best model-free baseline |

All criteria are judged on the conservative confidence-interval bound (`<=` uses the upper bound, `>=` uses the lower bound); an interval that straddles a threshold is INCONCLUSIVE. The confidence intervals resample whole episodes (`n_clusters = 200`).

## 2. Re-derived result (development arm, not sealed evidence)

Source: `/tmp/g7_latent_planner_arm.json` (S7 replay episodes). Re-derived with:

```bash
PYTHONPATH=. python scripts/g7_latent_planner_arm.py --from-json /tmp/g7_latent_planner_arm.json
```

| Criterion | Estimate | 95% CI | Threshold | Verdict |
|---|---|---|---|---|
| `paired_nll_vs_random` | -0.0245 | [-0.0746, 0.0213] | -0.01 | **INCONCLUSIVE** (interval straddles; upper bound above threshold) |
| `paired_nll_vs_greedy_ig` | +0.0226 | [-0.0124, 0.0641] | -0.005 | **INCONCLUSIVE** (interval straddles; point estimate is worse than greedy) |
| `information_per_observation_gain` | -0.0398 | [-0.0526, -0.0272] | 0.000 | **FAIL** (upper bound below threshold) |

Arm facts: 200 evaluation episodes, budget 6.0, best model-free baseline on the selection episodes = `fixed_sweep` (selection information per observation: random 0.1560, greedy 0.1375, max-uncertainty 0.1929, forecast-confidence 0.1636, fixed-sweep 0.1987).

Interpretation under the conservative verdict rule: one criterion fails outright and the other two are inconclusive, so the arm does not pass and the information criterion fails. This is a development-scope measurement (`counts_as_evidence = False`), not a sealed-test result, but it is consistent with the earlier finding (D-019) that the default planner is model-free greedy information gain and that no learned planner showed a significant advantage on the evaluated episodes.

## 3. Decision for 2.x

- **Ship G7 as a documented limitation.** The infrastructure (several planning strategies, equal-conditions evaluation, replay, audit) is useful; the claim that the world-model or latent planner is better than the greedy information-gain baseline is not supported.
- **Do not retune** the same development episodes, thresholds or planner hyper-parameters to chase a pass.
- A future planner needs a **new experimental hypothesis** and an **independent evaluation** (new episodes, pre-registered margin), not a rerun on these episodes.
- The scorecard keeps the failure visible; no change to G7's threshold file or gate definition was made in this step.
