# Master Roadmap

**Status:** NORMATIVE · **Version:** 1.0

Waves are dependency-ordered. Each wave has an exit gate; no wave starts before
the prior gate passes. The critical path runs through Wave 0 → 1 → 2 → 4 → 5.

| Wave | Name | Depends on | Exit gate |
|---|---|---|---|
| 0 | Repository and architecture lock | — | G0 |
| 1 | Deterministic foundations | 0 | G1 |
| 2 | Probabilistic inference foundation | 1 | G2/G3/G4 |
| 3 | Visual perception | 1, 2 (interfaces) | G5 |
| 4 | Evidence and belief intelligence | 1–3 | G6 (synthetic) |
| 5 | First vertical slice | 1–4 | G6 (real data) |
| 6 | Temporal world model | 5 | World-model gate |
| 7 | Adaptive perception | 5, 6 | G8 |
| 8 | Memory and continual learning | 5 | Memory gate |
| 9 | Multimodal expansion | 5 | Modality gate |
| 10 | Causal reasoning | 5, 8 | G9 |
| 11 | Unified RHAN | all | End-to-end gate |

## Program rules

- No wave may claim a later gate.
- Every wave produces a manifest, tests, and a status update.
- A failed gate rolls back to the last passing wave; code is not deleted.
- Parallel work is allowed only within a wave, never across a dependency edge.
