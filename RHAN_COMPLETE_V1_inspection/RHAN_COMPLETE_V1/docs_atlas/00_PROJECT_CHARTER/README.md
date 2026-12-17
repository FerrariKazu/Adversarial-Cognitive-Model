# 00 — Project Charter

## Identity
RHAN COMPLETE v2 is a modular research system for multi-view visual intelligence: a frozen image
encoder, an object-centric representation, per-observation reliability, evidence integration with an
auditable ledger, a decoder-free predictive world model, active perception, a reasoning controller
that can only propose, and a causal experiment engine for simulated closed worlds.

## Status
Everything is implemented and tested on a synthetic fixture on a CPU. Nothing trained on real data.
No scientific gate run on real data; none passed.

## Non-goals
- No claims of scientific validation.
- No import or modification of historical Stage 0A/0B/RHAN-IM/RHAN-Bi-v1.
- No dataset or model-weight downloads by the code.
- No proprietary runtime dependency (controller has a deterministic fallback).

## Provenance labels
Every value crossing a subsystem boundary carries one of: OBSERVED, INFERRED, PREDICTED, SIMULATED.
Only OBSERVED records enter the evidence ledger.

## Source authority
- `README.md` (status table)
- `docs/LIMITATIONS.md`, `BLOCKERS.md`
- `IMPLEMENTATION_DECISIONS.md` (D-xxx)
