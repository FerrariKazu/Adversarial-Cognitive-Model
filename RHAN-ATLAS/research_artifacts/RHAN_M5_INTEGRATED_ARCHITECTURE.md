# RHAN_M5_INTEGRATED_ARCHITECTURE

## Components
- Evidence Ledger (M2): append-only retention, provenance, RNG refs.
- Evidence Assessment (M4-A): quality, novelty, contribution, computation (independent).
- Evidence Relationship Graph (M4-C): typed provenance relationships, online/offline availability.
- Evidence Reasoning Layer: deterministic scheduler using assessment + graph.
- Processing Scheduler: bounded selection under compute budget.
- Recurrent MulMON: frozen checkpoint, unchanged inference.
- State Assessment/Audit: displacement recorded, not equated with information gain.
- Query Predictions: held-out query-view reconstruction primary endpoint.
- Performance Evaluation: paired scene-level stats, bootstrap CIs.

## Boundaries
- All received evidence retained regardless of scheduling.
- Offline measurements never enter online decisions.
- No learned controller; no training.
- Oracle never deployed.

## Implementation
- Canonical module: `MulMON_REPRODUCTION/m5.py` (+ alias shims).
- Scripts: `MulMON_REPRODUCTION/scripts/run_m5_*.py`.
- Tests: `tests/test_m5_*.py`, `tests/test_rhan_m5_assets.py`.
