# RHAN COMPLETE V2 — Documentation Atlas

This folder mirrors the RHAN-ATLAS numbered-section layout for the RHAN COMPLETE V2 codebase.
Each section folder holds markdown documents. The authoritative sources remain `docs/`, `README.md`,
`ARCHITECTURE` (in docs/), `BLOCKERS.md`, `IMPLEMENTATION_DECISIONS.md` and `IMPLEMENTATION_MANIFEST.md`.

## Status (read first)

Everything is implemented and tested on a synthetic fixture on a CPU. Nothing has been trained on
real data. No scientific gate has been run on real data and none has passed. See
`19_LIMITATIONS_AND_DEFERRED_CAPABILITIES/` and `docs/LIMITATIONS.md`.

## Sections

- `00_PROJECT_CHARTER` — identity, scope, non-goals, source authority
- `01_REPOSITORY_AUDIT` — inventory, gaps, reusable components
- `02_SYSTEM_ARCHITECTURE` — subsystems, data flow, runtime profiles
- `03_PERCEPTION` — encoder (W0), semantic head, object representation (W1)
- `04_OBSERVATION_AND_EVIDENCE` — reliability (W2), evidence records
- `05_PROBABILISTIC_INFERENCE` — belief integration (W3)
- `06_BELIEF_AND_WORLD_MODEL` — predictive world model (W4)
- `07_ADAPTIVE_INTELLIGENCE` — active perception (W5), controller (W6)
- `08_CAUSAL_REASONING` — causal engine (W7)
- `09_MEMORY` — memory subsystems
- `10_TRAINING` — training, resumption, GPU/Kaggle
- `11_SOFTWARE_ENGINEERING` — runner, CLI, storage, export
- `12_SCHEMAS` — data contracts and stage manifests
- `13_AUDIT_AND_REPRODUCIBILITY` — hashing, vault, provenance
- `14_VALIDATION` — gates G0–G11
- `15_IMPLEMENTATION_ROADMAP` — stages S0–S9 (+ S10)
- `16_ARCHITECTURE_DECISIONS` — D-xxx decisions
- `17_RESEARCH_TRACEABILITY` — research to code mapping
- `18_REFERENCE_EXAMPLES` — public API examples
- `19_LIMITATIONS_AND_DEFERRED_CAPABILITIES` — blockers and limits
