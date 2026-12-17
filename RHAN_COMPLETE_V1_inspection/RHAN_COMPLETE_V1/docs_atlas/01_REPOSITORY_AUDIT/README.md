# 01 — Repository Audit

## Package layout (`rhan/`)
encoders, datasets, objects, reliability, evidence, belief, ledger, world_model, active_perception,
controller, causal, simulator, evaluation, orchestration, api, storage, training, kaggle, core,
perception.

## Supporting
configs/ (YAML per subsystem and profile), notebooks/ (12), kaggle/ (wrappers), scripts/, examples/,
tests/ (unit, integration, invariants, leakage, resume, synthetic), docs/.

## Key files
- `BLOCKERS.md` — open facts that need a person.
- `IMPLEMENTATION_DECISIONS.md` — reversible engineering decisions (D-0xx).
- `IMPLEMENTATION_MANIFEST.md` + `MANIFEST.sha256` — file inventory with hashes.
- `PROGRESS.md` — build log.

## Gaps (see BLOCKERS.md)
Stage 1B interface spec (now promoted to project spec stage1b-v1), encoder weight hash, dataset
terms, real language model for controller, action-labelled data. G6/G9/G10 blocked by open blockers.
