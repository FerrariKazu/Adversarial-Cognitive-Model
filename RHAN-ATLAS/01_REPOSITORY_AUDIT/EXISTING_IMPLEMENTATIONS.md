# Existing Implementations

**Status:** HISTORICAL · **Version:** 1.0

## Functional application

| Component | Location | What it actually does |
|---|---|---|
| Streamlit entry | `applications/rhan_visual_evidence_workbench_v1/app.py` | Navigation shell, session state |
| Backend features | `.../backend/features.py` | Frozen DINOv2 ViT-B/14 embeddings, SHA-256 over decoded RGB pixels, similarity diagnostics |
| Backend model | `.../backend/model.py` | Multinomial logistic regression head (`models/head.npz`) |
| Aggregation | `.../backend/aggregation.py` | Frame mean, group mean, order-invariant aggregation |
| Provenance | `.../backend/provenance.py` | Annotation-only trust, missing-provenance fallback |
| Pages | `.../pages/01_Home.py` … `05_Demo_Scenarios.py` | Home, workspace, baseline comparison, validation, demos |
| Tests | `.../tests/test_workbench.py` | 11 tests |
| Acceptance | `.../acceptance/` | AppTest e2e, canonicalization audit, provenance audit, performance reproduction |

Limits: 3 classes, cached features for demo sequences, no entity tracking, no
particle filter, no temporal lag, no audited decision path.

## Probabilistic / evidence prototypes

| Component | Location | Status |
|---|---|---|
| V3 belief model | `research/rhan_v3_grounded_evidence/src/` | Implemented, historical |
| V3.1 structural layer | `research/rhan_v3_1_structural_evidence/src/structural.py` | Exact canonicalisation, gating, grouping; 14 tests |
| V3.1 mixture | `.../models_v31.py` | Implemented, rejected (K=2 worse) |
| V2 benchmark/models | `research/rhan_evidence_system_v2_validation/src/` | Implemented, negative/null result |
| Visual validity | `research/rhan_visual_evidence_validity_v1/src/` | Implemented; 10 tests; exploratory |
| Stage 1C evaluator | `research/stage1c_final_evaluation_v1/` | Frozen, test partition exposed |
| Stage 1D design | `research/stage1d_design_closure_v1/` | Design-only, conditional |

## Adversarial / RHAN legacy code

`rhan_core/` (beliefs, precision, gaze, predictive coding), `rhan_im/` (gate1,
gate2, belief, geometry, policy, SDT), `noesis_vision/RHAN_NXA/` (NXA proposals).
These implement different research questions. They are reusable patterns only and
must not be imported as the target perception/inference core.

## Not implemented anywhere

FL-RBPF, entity-existence particles, Murty/branch-and-bound assignment, UKF,
fixed-lag checkpoints, world model, active perception loop, causal registry,
memory subsystem, audit replay, typed evidence factors.
