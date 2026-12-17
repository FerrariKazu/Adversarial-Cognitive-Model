# RHAN_M5_SCHEDULER_SPECIFICATION

## Inputs available pre-update
Quality: input validity, blur, brightness, contrast, (state-conditioned residual/NELBO only if previewed, with cost counted).
Novelty: exact duplicate hash, viewpoint diff, image diff, patch diff, existing graph relationships.
History: previously processed observations, processing count, current state ref, budget.

## Latent displacement
Available only post-update; never used as pre-update feature.

## Policies
- Chronological: earliest K.
- Uniform: spread across sequence.
- Max viewpoint diversity: greedy max-min viewpoint distance.
- Quality-only: validated input quality, no semantic novelty.
- Multi-axis: Pareto/lexicographic over quality and novelty, no scalar collapse.
- Random: predefined seeds.
- Oracle: offline upper bound only.

## Tie-breaking
Deterministic by observation_order, frame_index, source_scene_id, source_view_id, evidence_id.

## Resource accounting
Preview evals, assessment computations, graph queries, recurrent updates, query predictions, selection overhead.

## Output
Selected observation subset + decision trace + resource account.
