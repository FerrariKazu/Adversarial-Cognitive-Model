# 02 — System Architecture

## Subsystems W0–W7
See `docs/ARCHITECTURE.md`. Summary:

| W | Package | Role |
|---|---|---|
| W0 | encoders, datasets | Frozen DINOv2 ViT-B/14 feature cache (pinned revision) |
| W1 | objects | Object-centric representation, mask head, Slot Attention, tracker |
| W2 | reliability | Per-observation evidence, calibration, ensembles, shift, selective risk |
| W3 | evidence, belief, ledger | Evidence integration, belief revision, hash-chained ledger |
| W4 | world_model | Decoder-free predictive model in feature space |
| W5 | active_perception | View selection under cost budget |
| W6 | controller | Reasoning controller (proposes only, deterministic fallback) |
| W7 | causal | Causal experimental engine (simulated, closed space) |

## Data flow
IMG -> W0 -> W1 -> W2 -> ledger -> W3 -> decision. W1 -> W4 (PREDICTED) -> W5. W3 -> W5.
W6 proposes to W5. W7 separate simulated ledger.

## Runtime profiles
smoke_cpu (CPU, no data) and kaggle_t4x2 (2x T4, resumable 5h sessions).
