# Repository Inventory

**Status:** HISTORICAL (audit snapshot) · **Version:** 1.0 · **Date:** 2026-11-25
**Method:** read-only inspection. No file outside `RHAN-ATLAS/` was modified.

## Top-level structure (relevant)

| Path | Kind | Relevance to RHAN-ATLAS |
|---|---|---|
| `research/` | 35+ research packages | Historical evidence and validity constraints |
| `applications/rhan_visual_evidence_workbench_v1/` | Streamlit app | Only functional RHAN application; demonstrates Gate 0/1/2/7 |
| `rhan_core/` | Python package | Reusable belief/precision/gaze/predictive-coding scaffolds (adversarial lineage) |
| `rhan_im/` | Python package | Information-maximisation prototype (gate1/2, belief, geometry, SDT) |
| `rhan_math/` | Proof/report assets | Mathematical reports, not implementation |
| `noesis_vision/RHAN_NXA/` | Docs + code | Later NXA research lineage; not the accepted target |
| `audit/` | Audit records | Stage 0A/0B preflight, freeze artifacts |
| `tests/` | 63 top-level test files | Existing tests; not the ATLAS harness |
| `checkpoints/`, `checkpoints_tier2/` | Model weights | Adversarial/vision lineage checkpoints |
| `config/`, `utils/`, `src/`, `training/` | Shared infra | Reusable patterns, not target components |
| `requirements.txt` | Environment | torch, torchvision, numpy, scipy, pandas, sklearn, PIL, timm, streamlit (via app) |

## Research packages inspected

`rhan_evidence_system_v1`, `rhan_evidence_system_v2_validation`,
`rhan_v3_grounded_evidence`, `rhan_v3_1_structural_evidence`,
`rhan_visual_evidence_validity_v1`, `stage1c_*`, `stage1d_*`,
`evidence_objective_redesign_v1`.

## Counts

- Indexed project files at conversation start: 1344.
- Detected test files: 81 (including research packages).
- Top-level `tests/`: 63 Python files.
- Git commits: 522; branch `main`.
- No `RHAN-ATLAS/` existed before this assignment.
- No document matching "Full Vision v0.4" or Amendments 1.1–1.3 was found.

## Environment

- Linux (WSL2 detected by Streamlit), Python 3.10, Streamlit 1.60.0.
- PyTorch stack present; CPU execution assumed for the vertical slice.
- No browser binary (`Chrome: not found`) at audit time; the workbench has an
  AppTest harness instead.
