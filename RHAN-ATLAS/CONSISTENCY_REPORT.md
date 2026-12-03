# Architectural Consistency Report

**Status:** NORMATIVE · **Version:** 1.4 · **Date:** 2026-11-27
**Status snapshot:** gate statuses in this report reflect
`14_VALIDATION/ACCEPTANCE_MATRIX.md` v1.5 and `VERIFICATION_LOG.md` v2.2.

## 24-point audit

PASS requires explicit evidence. Ambiguity is recorded as CONDITIONAL or FAIL;
no PASS is granted from documentation alone.

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Every subsystem has one ownership boundary | PASS | `02_SYSTEM_ARCHITECTURE/SUBSYSTEM_REGISTRY.md`; SS7 is sole posterior writer |
| 2 | No competing authoritative world states | PASS | `CANONICAL_WORLD_STATE.md`; projections keyed by `belief_version` |
| 3 | Producer/consumer semantics match | PASS | `SYSTEM_CONTRACT.md`; `12_SCHEMAS/` validated by `14_VALIDATION/harness/validate_schemas.py` |
| 4 | Every probabilistic variable defined | PASS | `JOINT_PROBABILITY_MODEL.md`; unsourced equations labeled IMPLEMENTATION DETAIL (U-01) |
| 5 | Every distribution properly conditioned | PASS | Factors condition on state/model/scope; `DEPENDENCE_MODEL.md` |
| 6 | Every factor has proposition scope | PASS | `EVIDENCE_FACTOR_MODEL.md`; `proposition` enum in schema |
| 7 | No observation counted twice | PASS | Applied-id ledger and canonicalization; `IMPORTANCE_WEIGHTING.md` §3 |
| 8 | Dependence never becomes independent evidence | PASS | `DEPENDENCE_MODEL.md`; sensitivity set with `authoritative_single_posterior=false` |
| 9 | Particle existence and assignment agree | PASS | Assignment conditioned on `T^{(k)}`; no extra multiplier |
| 10 | Murty/B&B spaces partitioned | PASS | ADR-003; `verify_murty.py`, `verify_branch_and_bound.py` |
| 11 | Residual guarantees correctly scoped | PASS | Assignment truncation only; `BRANCH_AND_BOUND.md` |
| 12 | MC error not confused with truncation error | PASS | Separate status fields in `FL_RBPF_SPECIFICATION.md` |
| 13 | Cross-entity covariance limitation explicit | PASS | ADR-002/ADR-012; `UNSUPPORTED_METRIC_GEOMETRY` |
| 14 | Filtering/smoothing/boundary consistent | PASS | ADR-007; boundary is forward filtering posterior |
| 15 | Static batch policy matches order tests | PASS | `FL_RBPF_SPECIFICATION.md`; `verify_runtime_lifecycle.py` |
| 16 | Training losses have target provenance | PASS | `DATA_AND_SUPERVISION.md`, `OBJECTIVES_AND_LOSSES.md` |
| 17 | Parameter ownership and gradients explicit | PASS | `TRAINING_ARCHITECTURE.md` |
| 18 | Active computation creates no independent evidence | PASS | ADR-008; `creates_new_observation=false` |
| 19 | Predictive models not mislabeled causal | PASS | `08_CAUSAL_REASONING/`; `NOT_IDENTIFIED` |
| 20 | Memory does not duplicate historical evidence | PASS | `09_MEMORY/`; replay once |
| 21 | Decisions respect uncertainty/completeness | PASS | `DECISION_AND_ABSTENTION.md`; `decision.schema.json` |
| 22 | Resource limits cannot silently break math | PASS | `APPROXIMATION_AND_FAILURE_SEMANTICS.md`; `INCOMPLETE` |
| 23 | Validation claims do not exceed evidence | PASS | `CLAIMS_HIERARCHY.md`, `IMPLEMENTATION_STATUS.md` |
| 24 | Historical findings unchanged | PASS | `17_RESEARCH_TRACEABILITY/HISTORICAL_FINDINGS.md`; new entries are additive |
| 25 | Research-design decisions separated from normative architecture | PASS | ADR-014 is research-design; ADR-015 is historical evidence; neither changes the FL-RBPF or its contracts |
| 26 | Source authority reconciled with supplied originals | **PARTIAL** | v0.4 and Amendment 1.1 are byte-verified and archived; Amendments 1.2/1.3 remain absent; no clause-level class assigned |

## Unresolved items (not concealed)

| ID | Item | Impact | Resolution path |
|---|---|---|---|
| U-01 | v0.4 and Amendment 1.1 are archived byte-for-byte; Amendments 1.2 and 1.3 are absent; the ten-topic clause comparison is incomplete | No source topic is classified as CONSISTENT; equations remain implementation detail where unsourced; U-01 is still OPEN | Supply Amendments 1.2/1.3; complete the clause comparison; then diff `04_`/`05_` and close U-01 |
| U-02 | Birth/survival/clutter parameters require calibration | Assignment behavior depends on them | Estimate from training data; store in artifact |
| U-03 | Five-view numbers are illustrative | Not evidence | Keep labeled ILLUSTRATION |
| U-04 | Validation thresholds are proposed | Gates not frozen | Justify on selected domain before release |
| U-05 | Waves 0–3 implemented; Wave 2 filter remainder closed by C1 (2026-11-27): G3 PASS (protocol), G4 FAIL against proposed thresholds (measured, unchanged, original and post-C1-C), C1-C smoothing PARTIAL; G5–G9 NOT RUN | Real perception training/evaluation incomplete; G4 contract items open (proposal contract, support criterion — register AI-007/AI-018) | Freeze the proposal contract by ADR and re-run G4; close G5 under the approved ADR-016 scope; freeze the synthetic-G6 contract; then Waves 4–5 |
| U-08 | GPU determinism tolerance undefined | Replay comparison | Measure and declare before GPU use |
| U-09 | Forge `legacy/stage1cd/FINDINGS.md` absent | ADR-014/015 cannot quote the original; no Stage1CD archive exists | Supply and archive the original byte-for-byte; re-audit ADR-014/015 |
| U-10 | Forge versioned-hash semantics absent | ADR-004 accurately records the unversioned scheme, but cannot define a version ID, prefix-vs-metadata design, or migration | Supply the Forge hash source or accept a separate explicit scheme decision |

Resolved in this closure pass: U-06 (relative `$ref` resolver validated), U-07
(`belief_snapshot` relative references validated).

## Verdict

The blueprint is internally consistent at the specification level for the scope
covered by explicit evidence above. U-01, U-05, U-09, and U-10 remain material
limitations and are not concealed. No historical result was changed, no reported
power result was promoted to verified, and no certification condition was added to
Stage 1C retroactively. Wave 3 implementation does not change G0–G2. As of the
2026-11-27 C1 pass (ACCEPTANCE_MATRIX v1.5, VERIFICATION_LOG v2.2): G3 is `PASS`
(protocol); G4 is `FAIL` against the proposed thresholds (measured, post-C1-C);
C1-C fixed-lag smoothing is `PARTIAL`; G5–G9 remain `NOT RUN` (G5-v2 contract
drafted under ADR-016; ADR-016 partially approved).
