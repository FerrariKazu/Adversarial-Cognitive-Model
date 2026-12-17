# RHAN_M4A_VALIDATION_REPORT

## Signal consistency

Quality signals (residual, NELBO, etc.) extracted deterministically from inputs/model outputs. Consistent within dataset (CLEVR-MV/Aug exploratory). Normalization calibrated per checkpoint+dataset via SignalNormalizer.

## Novelty descriptors

Camera rotation/translation diff (viewpoint novelty) kept separate from image/patch diffs (visual novelty) and from semantic complementarity (not computed). Exact duplicate status via input hash.

## Assessment records

Complete provenance (see provenance audit). 14 functional tests pass.

## Recurrent computation separation

State change (latent displacement) recorded separately from information gain; explicitly noted as not automatically useful.

## Offline contribution isolation

Verified: online path does not access query GT; offline only when explicitly provided.

## Determinism

Same input+metadata yields identical assessment output (test_deterministic_output). Invariance verified (5 scenes, max diffs 0.0).

## Natural-image validity

Not claimed. CLEVR-MV/Aug only.