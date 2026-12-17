# RHAN_M5_RESOURCE_REPORT

## Accounting
ResourceAccount tracks: preview_evaluations, assessment_computations, graph_queries, recurrent_updates, query_predictions, selection_overhead_ms.

## Execution
- Scenes evaluated: 980 (test scenes 20..999; scenes 0..19 excluded as development due to prior smoke-test exposure).
- Budgets: [1, 2, 3, 5].
- Policies: ['original_mulmon', 'chronological', 'uniform', 'max_viewpoint_diversity', 'quality_only', 'multi_axis', 'random', 'oracle'].
- Random seeds: [0, 999, 20260403].
- Bootstrap resamples: 10000.

## Result
- Full benchmark completed on official GQN-Jaco test split with latent_dim=32 checkpoint.
- Query reconstruction RMSE reported as primary endpoint. No segmentation (no GT labels).
- Equal-update comparisons: all policies process exactly k observations.
- Selection overhead: deterministic, sub-millisecond per scene (measured in unit tests on synthetic candidates); not separately re-benchmarked per scene.

## Principle
Adaptive computation is not declared successful unless selection overhead is justified by saved recurrent updates; complete performance-vs-computation frontier reported via budgets 1/2/3/5.
