# Architecture Gaps

**Status:** NORMATIVE · **Version:** 1.0

| Gap | Consequence | Wave |
|---|---|---|
| No immutable `ObservationRecord` with acquisition identity | Duplicate/retransmission semantics cannot be enforced | 1 |
| No typed evidence factor/group contracts | Proposition-scoped likelihoods impossible | 1, 4 |
| No entity-existence particles | Existence and assignment conflated | 2 |
| No Murty / branch-and-bound enumeration | No bounded global assignment | 2 |
| No square-root UKF | No continuous geometry/motion state | 2 |
| No fixed-lag checkpoint | No smoothing or replay | 2 |
| No MH rejuvenation | Particle impoverishment unaddressed | 2 |
| No world model or event model | Prediction is a label, not a state forecast | 6 |
| No active sensing/computation separation | Refinement could be mistaken for new evidence | 7 |
| No causal registry | No identified intervention claims | 10 |
| No memory classes | History cannot be revised without re-counting | 8 |
| No audit replay | Decisions cannot be reconstructed | 1, 13 |
| No typed schemas/JSON Schema | Interfaces ambiguous | 1, 12 |
| No exact-enumeration oracle | Inference correctness untestable | 2, 14 |
| No calibration pipeline | Probabilities presented without validation | 4, 10 |
| No resource governor tied to math | Budget overflow could silently truncate | 11 |
| ~~Missing v0.4 dossier in repository~~ **RESOLVED (2026-11-27)** | v0.4 source archived and byte-verified at `00_PROJECT_CHARTER/SOURCE_AUTHORITY/verbatim/RHAN_FULL_VISION_ARCHITECTURE_v0.4_source.txt`; Amendments 1.2/1.3 remain missing (U-01, CONSISTENCY_REPORT) | 0 |

## Conflict register

| Existing behaviour | Target contract | Resolution |
|---|---|---|
| Workbench averages frame features and emits a label | FL-RBPF posterior owns state | Keep workbench as a Gate 0/1/2 demo, not RHAN inference |
| V3.1 uses DeepSets with grouping flag | FL-RBPF is the committed inference core | Historical baseline only; do not extend |
| `rhan_core` recurrent belief vector | Structured particle posterior | Do not import; reimplement contracts |
| Similarity diagnostics shown next to predictions | Similarity must never suppress evidence | Label as diagnostic; no control coupling |
| Filename-derived frame numbers in some legacy code | Annotation-only identity | Forbid in target; validated sequence IDs only |
