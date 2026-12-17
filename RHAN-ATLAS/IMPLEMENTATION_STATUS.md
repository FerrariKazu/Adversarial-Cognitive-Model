# Implementation Status

**Status:** HISTORICAL · **Version:** 1.5 · **Date:** 2026-11-27
**Rule:** documentation completeness never advances a capability's evidence level.
**Status snapshot:** gate and capability statements below reflect
`14_VALIDATION/ACCEPTANCE_MATRIX.md` v1.5 and `VERIFICATION_LOG.md` v2.2
(2026-11-27).

## Evidence levels

Specified → Designed → Implemented → Functionally verified → Experimentally
demonstrated → Generalized → Operationally validated.

## Capability matrix

| Capability | Level | Evidence / location |
|---|---|---|
| System architecture | Specified | This blueprint |
| Data contracts / JSON Schema | Specified + schema-validated (Wave 0.1) | `12_SCHEMAS/`; `14_VALIDATION/harness/validate_schemas.py` |
| Typed record contracts | Implemented + functionally verified (Wave 1.1) | `rhan_atlas/contracts/records.py`; Draft 2020-12-only binding, all 11 schemas round-trip, deep-frozen nested state |
| Observation manager / hashes / canonicalization | Implemented + functionally verified (Wave 1) | `rhan_atlas/observation/`; P-01/P-02/P-03 |
| Evidence factor/group/dependence records | Implemented + functionally verified data semantics (Wave 1) | `rhan_atlas/evidence/`; P-05/P-06 |
| Audit hash chain + SQLite index | Implemented + functionally verified (Wave 1) | `rhan_atlas/audit/`; tamper tests |
| Canonical serialization / checkpoints | Implemented + functionally verified (Wave 1) | `rhan_atlas/serialization/`; P-13 |
| Typed runtime config / limits | Implemented + functionally verified (Wave 1) | `rhan_atlas/config/`; invariant/bound tests |
| Exact duplicate canonicalisation | Implemented + functionally verified (workbench/V3.1) | V3.1 TV 0.00000; workbench tests |
| Verified-untrusted neutrality | Implemented + functionally verified (V3.1) | TV 0.00000 |
| Provenance grouping | Implemented + experimentally demonstrated (development) | V3.1 hc 0.583→0.460 |
| Mean-feature baseline | Implemented + demonstrated | Stage 1C 0.9100 |
| FL-RBPF | Implemented (Wave 2 C1) + functionally verified in the stated domain (small discrete T=1/T=2 cases; G4 FAIL vs proposed thresholds) | `rhan_atlas/belief/filter.py`; `tests/test_rhan_atlas_c1_probabilistic.py`; `g4_flrbpf_kl_report_after_c1c.json`; forensic `WAVE_02_C1_G4_FORENSIC_REPORT.md` |
| Particle existence / birth / death | Implemented (Wave 2 C1, fixed existence) + functionally verified | `rhan_atlas/inference/particles.py`; C1-B exact T=1/T=2 checks; existence-vector enumeration remains unsupported |
| Murty / branch-and-bound | Implemented + functionally verified (Wave 2, additive and non-additive small oracle cases) | `rhan_atlas/inference/`; Wave 2 suites; `murty_oracle_check.py`, `bb_residual_check.py` |
| Exact enumeration oracle | Implemented + functionally verified (Wave 0.2) | `rhan_atlas/verification/oracle.py`; `tests/test_rhan_atlas_oracle.py` |
| Square-root UKF | Implemented + functionally verified (C1-A; G3 protocol PASS) | `rhan_atlas/inference/ukf.py`; `g3_nees_report.json`; `harness/ukf_check.py` |
| Fixed-lag checkpoint | Implemented + functionally verified (C1-C process-restart) | `rhan_atlas/belief/checkpoint.py`; six RNG streams round-trip |
| MH rejuvenation | Implemented + verified in the supported domain (constant-target defect fixed; current-epoch target exact; retained-lag target tested on small cases) | `rhan_atlas/inference/mh.py`, `rhan_atlas/belief/filter.py`; `WAVE_02_C1_C_CHECKPOINT_MH_SMOOTHER.md` |
| Fixed-lag smoothing | Implemented; **PARTIAL** independent-smoother agreement (T=2 discrete smoothed KL median 0.00625, p95 0.12075; 16 missing exact entities in 80 epoch comparisons) | `rhan_atlas/belief/smoothing.py`; `harness/smoother_check.py`; `VERIFICATION_LOG.md` v2.2 |
| Evidence factor compiler | Specified | `04_.../EVIDENCE_FACTOR_MODEL.md` |
| Dependence / sensitivity bands | Specified | `DEPENDENCE_MODEL.md`; not validated |
| Reliability | Specified / PROVISIONAL | `RELIABILITY_AND_QUALITY.md`; not validated |
| Conflict retention | Specified | `CONFLICT_MODEL.md` |
| World model | Specified / PROVISIONAL | `06_.../PREDICTIVE_WORLD_MODEL.md` |
| Active sensing / computation | Specified / PROVISIONAL | `07_.../` |
| Causal registry | Specified / DEFERRED | `08_.../` |
| Memory | Specified | `09_.../` |
| Audit replay | Specified | `13_.../` |
| Visual encoder | Implemented + contract-verified (Wave 3); real-data trained heads not built | `rhan_atlas/perception/`; 18 tests; DINOv2 ViT-B/14 adapter checkpoint check |
| Visual ontology / factor compiler | Implemented + contract-verified (Wave 3); no real calibration artifact | `rhan_atlas/perception/{ontology,factor_compiler}.py` |
| Calibration | Artifact machinery implemented; no real validation-fitted artifact; G5/G7 not established | `10_.../CALIBRATION.md`; `perception/calibration.py` |
| RHAN superiority | **Not supported** | Stage 1C negative |
| Learned recurrent core | **Not supported** | V2/V3 |
| Complementarity | **Unsupported** | V3.1 K=2 failed |
| General dependence detection | **Not established** | Visual validity ICC weak/vanishes |
| Stage 1D | **Conditional, not run** | design closure |
| M2 | **Non-confirmatory; primary condition incomplete** | pilot |
| Stage 1C certified near-duplicate handling | **NOT TESTED** | ADR-015; exact repeats and dataset leakage adjudication are not certified near-duplicate inference |
| Forge 1 pp non-inferiority power result | **REPORTED / UNVERIFIED** | ADR-014; Forge calculation missing; local Stage 1D values do not reproduce approximately 1,300 |
| Versioned content-hash scheme | **UNRESOLVED** | ADR-004; runtime is unversioned SHA-256; U-10 |

## Gates

- G0: `PASS` (Wave 0.1 + Wave 0 skeleton; see `VERIFICATION_LOG.md`).
- G1: `PASS` for the Wave 1 foundation criteria (duplicate invariance, neutral-factor
  zero, byte-stable serialization), including the Wave 1.1 Draft 2020-12-only and
  deep-immutability audit. P-04 posterior order invariance remains deferred to the
  wave that implements posterior updates; no inference gate is claimed here.
- G2: `PASS` for the Wave 2 discrete-assignment criteria: additive Murty and
  non-additive branch-and-bound agree with the independent oracle on all
  supported small cases, dispatch is disjoint, factors are applied exactly once,
  and certified residual bounds cover exact omitted mass. The 2026-11-26
  adversarial audit corrected equal-mass Murty top-K settling, conflicting
  duplicate factor-ID handling, and pruning below the current K-th mass; see
  `14_VALIDATION/WAVE_02_TRACEABILITY.md` and
  `14_VALIDATION/WAVE_02_ADVERSARIAL_AUDIT.md`. The follow-up zero-mass audit
  made structural top-K versus posterior-mass completeness explicit and aligned
  B&B zero-branch retention; see `14_VALIDATION/WAVE_02_ZERO_MASS_AUDIT.md`.
- G3: `PASS` (C1 protocol, 2026-11-27) — 2000-trial NEES, normalised 0.9833 in
  the χ² 95% interval; coverage 0.9475 in the binomial 95% interval. Evidence:
  `14_VALIDATION/g3_nees_report.json`, `harness/g3_nees.py`,
  `tests/test_rhan_atlas_c1_probabilistic.py`.
- G4: `FAIL` against the proposed thresholds (measured, not passed), both in the
  original run and in the post-C1-C rerun with thresholds unchanged. Current
  record: `g4_flrbpf_kl_report_after_c1c.json` (T=1 per-detection KL median
  0.00856, p95 0.08103; T=2 median 0.10893, p95 0.91316). Forensic diagnosis and
  open contract items: `WAVE_02_C1_G4_FORENSIC_REPORT.md`,
  `ARCHITECTURAL_INCONSISTENCY_REGISTER.md` (AI-007, AI-018).
- G5–G9: `NOT RUN`. G5 remains `NOT RUN`; the Wave 3 contract and synthetic tests
  do not demonstrate held-out perception thresholds. G5-v1 scope reconciliation is
  PROPOSED (ADR-016, awaiting owner approval). See
  `14_VALIDATION/ACCEPTANCE_MATRIX.md` v1.5 and
  `14_VALIDATION/WAVE_03_G5_EVALUATION.md`.

## Wave 2 C1–C3 closure (2026-11-27)

C1 completed the Wave 2 filter remainder outside `RHAN-ATLAS/`:

- `rhan_atlas/inference/{ukf,particles,weights,resample,mh}.py` and
  `rhan_atlas/belief/{filter,checkpoint,smoothing,types}.py`: square-root UKF
  (α=0.9, β=2, κ=0), 512-particle population, systematic resampling at
  ESS < N/2, two-sweep MH, fixed-lag checkpoint with all six PCG64 streams, and
  fixed-lag smoothing.
- Verification: C1-A UKF vs dense Kalman to 1e-9 (**PASS**); C1-B exact T=1/T=2
  assignment posteriors and marginal likelihood (**PASS**); C1-C checkpoint
  serialization incl. process restart (**PASS**); C1-C MH target exact in the
  supported domain after the constant-target defect was found by the G4 forensic
  audit and fixed (**PASS in supported domain**); C1-C fixed-lag smoothing
  (**PARTIAL** — T=2 discrete smoothed KL median 0.00625, p95 0.12075; 16 missing
  exact entities in 80 epoch comparisons). Focused C1 tests 11/11; Wave 2
  regression 120/120; full current suite 200/200 (2026-11-27 re-run, this pass).
- G3 recorded `PASS` (protocol). G4 re-run after C1-C **fails** the proposed
  thresholds unchanged; the proposal/document contract mismatch (normative
  uniform proposal vs production posterior proposal) and the support criterion
  are open and recorded as register items AI-007 and the forensic §9.1 items.
- C2 (G5 feasibility audit) and C3 (synthetic-G6 acceptance proposal) are
  complete as records; `WAVE_03_G5_CLOSURE_PROPOSAL.md`,
  `WAVE_03_G5_SCOPE_RECONCILIATION.md`, and ADR-016 (PROPOSED) define the G5-v1
  scope pending owner approval. No threshold changed; no model trained; Wave 4
  not started.

This section is a status snapshot, not a gate claim. Documentation of C1 does
not advance any capability beyond the evidence cited above.

## Wave 3 visual perception (2026-11-26)

Wave 3 implements the visual measurement subsystem only:

- `rhan_atlas/perception/encoder.py`: deterministic 518 px preprocessing, verified
  DINOv2 ViT-B/14 adapter, 1×1/3×3 FPN at strides 14/28/56, 64-query deformable
  decoder, and stable `encode(image_batch) -> VisualMeasurements`.
- `heads.py`: objectness, box mean/log-variance, soft mask, category, color,
  visibility, geometry log-variance, object token, and scene token. Objectness is
  explicitly not existence.
- `ontology.py`: closed `visual-ontology-v1` proposition vocabulary and version
  rejection.
- `calibration.py`: validation-only per-head artifacts, temperature/vector scaling,
  NLL/Brier/ECE-15/reliability/class-ECE metrics, serialization, and explicit
  `UNCALIBRATED` status records.
- `factor_compiler.py`: calibrated full likelihood vectors, binary LLR, provenance,
  neutral-certificate validation, and geometry measurements. It never applies a
  posterior or invents dependence.

Verification: 18/18 Wave 3 tests pass; full Wave 0–3 regression is 189/189. The
real DINOv2 checkpoint hash `0b8b82…8c73` was verified and the adapter produced
layers 6/9/12 at `(1,1369,768)` on a 518 px input. This is not a G5 result. No
real calibration artifact was fitted; category has labels but no artifact, color
has no targets, visibility is synthetic-only, and box/mask records are absent from
the current Stage 1B manifest. **G5 remains NOT RUN.** See
`14_VALIDATION/WAVE_03_TRACEABILITY.md` and
`14_VALIDATION/WAVE_03_G5_EVALUATION.md`.

## Wave 2 production discrete assignment (2026-11-26)

Wave 2 implements production discrete assignment and enumeration only:

- `rhan_atlas/inference/assignment.py`: canonical detection-to-choice model,
  active-set `N_max`, exact structural counts, the square `R=N+2M` matrix,
  square Hungarian solver, rectangular private-slot relaxation, and factor
  evaluation.
- `rhan_atlas/inference/murty.py`: k-best Murty partitioning for additive
  problems, deterministic projection deduplication, top-K cap, and the
  `R_ub = (N_max-K) * Omega_{K+1}` residual-mass bound.
- `rhan_atlas/inference/branch_bound.py`: best-first B&B for non-additive joint
  factors, admissible per-node mass bounds, disjoint frontier accounting, and
  explicit `NO_ADMISSIBLE_BOUND`/`BUDGET` failures.
- `rhan_atlas/inference/dispatch.py`: disjoint Murty/B&B selection, explicit
  failure for malformed factor paths, and `enumerate`/`enumerate_assignments`
  entry points.
- `rhan_atlas/inference/result.py`: immutable enumeration status, separate
  resource counters, posterior-status labeling, MAP/marginals, and canonical
  result hashing.

Verification: all `171/171` focused tests pass (`126` prior + `45` Wave 2,
including 10 adversarial audit tests and 7 zero-mass contract tests).
The independent oracle check covers 60 Murty problems and 60 exhaustive plus 48
bounded B&B problems at `1e-10`; schema validation remains 11/11 with 22 fixtures.
G0/G1 remain `PASS`; **G2 is `PASS`**; G3–G9 remain `NOT RUN`.

## Wave 1 foundational runtime (2026-11-26)

Wave 1 implements the deterministic foundation layer outside `RHAN-ATLAS/`:

- `rhan_atlas/contracts/`: immutable dataclasses for all 11 canonical schemas,
  validated against the canonical JSON Schemas; nested cross-record references
  are typed.
- `rhan_atlas/observation/`: payload/content hashing, deterministic IDs, commit,
  append-only in-memory/JSONL stores, and deterministic duplicate canonicalization.
- `rhan_atlas/evidence/`: factor/group/dependence data, exact neutral-certificate
  checking, neutral-zero contribution, unknown-dependence validation, and the
  explicit zero-cost missed-detection baseline.
- `rhan_atlas/audit/`: append-only canonical JSONL with SHA-256 chain and SQLite
  query index.
- `rhan_atlas/serialization/`: canonical JSON, atomic writes, deterministic NPZ,
  and verified checkpoints.
- `rhan_atlas/config/`: typed `RuntimeConfig`, hard bounds, derived invariants,
  and config hashing.

Verification: Wave 1 suites `38 + 17 + 14 + 7 + 16 + 9 = 101/101` pass; prior Wave 0 and
Wave 0.2 suites remain `25/25`; schema validation remains 11/11 with all 22
fixtures. No production Murty/B&B, importance weighting, particle filter,
FL-RBPF, UKF, perception model, training, or active-perception policy was added.

## Wave 1.1 hardening audit (2026-11-26)

- Schema loading now requires JSON Schema Draft 2020-12, uses
  `Draft202012Validator` explicitly, validates each schema with
  `check_schema`, and fails closed if `jsonschema>=4.23`/`referencing` is
  unavailable. The Draft 7 fallback was removed and `jsonschema==4.23.0` is
  pinned in `pyproject.toml`.
- All immutable records recursively freeze input mappings/lists into
  `MappingProxyType`/tuples. New mutation tests cover observation metadata,
  belief snapshots, entity alternatives, evidence factors/groups, assignment
  projections, audit payloads, returned `to_dict()` copies, and serialization
  stability after attempted mutation.
- `MissedDetectionBaseline` is explicitly a structural zero-cost baseline
  (`STRUCTURAL_ZERO_BASELINE_NOT_P_D`), not `p_D`, visibility, or an empirical
  detection probability. `calibrated_missed_detection_log_mass()` fails closed
  because no calibrated miss model is defined in the canonical Wave 1 scope.

Verification: `126/126` focused tests pass, including `101/101` Wave 1/1.1 tests
and `25/25` prior tests; schema harness uses `jsonschema 4.23.0` and
`Draft202012Validator` for 11/11 schemas and 22 fixtures. G0/G1 remain PASS;
G2–G9 remain `NOT RUN`.

## Wave 0.2 exact-enumeration oracle (2026-11-26)

`rhan_atlas/verification/oracle.py` is now an executable, independent reference
for small bounded assignment problems:

- exhaustive recursion over detections with entity exclusivity and private
  birth/clutter slots;
- log-space unnormalized joint mass with per-assignment factor contributions;
- exact log partition, normalized assignment posterior, MAP, detection and
  missed-entity marginals, deterministic tie-breaking, and a result hash;
- optional existence enumeration and joint-factor providers;
- explicit limits `N <= 3`, `M <= 4`; oversized problems raise
  `OracleResourceLimitError` rather than truncating.

Verification: `tests/test_rhan_atlas_wave0_contracts.py` (4/4) and
`tests/test_rhan_atlas_oracle.py` (21/21) pass. Schema validation remains 11/11.
The oracle is not a production Murty/B&B/FL-RBPF/UKF implementation; G1–G9 remain
`NOT RUN`.

## Wave 0 implementation (2026-11-26)

Minimal Wave 0 skeleton implemented outside `RHAN-ATLAS/`:

- `rhan_atlas/__init__.py`, `rhan_atlas/contracts/*` freeze subsystem names,
  schema ids, and version strings.
- `rhan_atlas/verification/oracle.py` provides the Wave 0.2 exact-enumeration oracle.
- `pyproject.toml` declares the package and pytest layout.
- `tests/test_rhan_atlas_wave0_contracts.py` passes (4/4); the Wave 0.2 oracle tests pass (21/21).

G0 exit criterion evidence: schemas validate, manifest verifies, subsystem
registry present, consistency report updated.

## Wave 0.1 consistency closure (2026-11-25)

Wave 0.1 repairs internal consistency only. It does not implement the runtime,
train models, download datasets, or modify research packages. All G0–G9 remain
`NOT RUN`.

- Data contracts / JSON Schema: 11 schemas updated, strict `additionalProperties:false`,
  Draft 2020-12 `$schema`, relative `$ref`s; 22 positive/negative fixtures;
  `validate_schemas.py` PASS.
- Murty matrix, B&B residual mass, particle budgets, importance weighting, UKF,
  dependence, and runtime lifecycle harness scripts PASS.
- Source-authority archive created; U-01 remains OPEN (originals absent).
- ADR-010 superseded by ADR-013; ADR-011 and ADR-012 added.

## Documentation and research-traceability integration (2026-11-26)

This pass added provenance records only. It did not change inference code, schemas,
or gate criteria.

- `ADR-014` records the Forge 1 pp / approximately 1,300-sequence result as
  **REPORTED / UNVERIFIED**. The Forge calculation, equation, alpha, power,
  discordance, design, allocation, and clustering assumptions were not located.
- `ADR-015` records that Stage 1C did not test certified near-duplicate handling.
  Exact-duplicate invariance and dataset near-duplicate leakage adjudication are
  not substitutes for that missing condition.
- `ADR-004` now records the actual unversioned decoded-RGB SHA-256 contract. No
  version prefix, scheme field, or migration was invented because the Forge
  versioning source is absent.
- v0.4 and Amendment 1.1 are archived byte-for-byte with actual hashes. Amendments
  1.2/1.3 remain missing; U-01 remains **OPEN** and the clause-level comparison is
  incomplete.
- `legacy/stage1cd/FINDINGS.md` was not located. U-09 and the traceability note
  remain open.

No capability level advanced. G0–G2 remain `PASS` for their existing criteria;
G3–G9 remain `NOT RUN`.

## Next action

*Status snapshot 2026-11-27 (supersedes the pre-C1 wording of this section):*
the Wave 2 filter remainder (UKF, particles, weighting, resampling, MH,
checkpoint, smoothing) is implemented and C1-verified; G3 is `PASS`; G4 is
`FAIL` against the proposed thresholds (original and post-C1-C reruns). The
smallest valid closure is now: (1) freeze the importance-weight proposal
contract by ADR and resolve the smoothing/checkpoint-MH ordering questions
(register AI-007, AI-018), then re-run G4; (2) close G5 under the ADR-016 scope
once approved (trained heads, validation-only calibration, frozen thresholds,
untouched sequence-disjoint holdout); (3) freeze the synthetic-G6 (G6-S)
acceptance contract. Wave 4 remains blocked on G4 PASS, G5 PASS, and the frozen
G6-S contract. Do not start particle-filter-consuming Wave 4 subsystems, belief
revision, or active perception. P-04 posterior order invariance remains
deferred; U-01, U-09, and U-10 remain OPEN; no calibrated
missed-detection/`p_D` model or `entity_present` factor is defined. ADR-014 and
ADR-015 are planning and evidence records, not authorization to start a
confirmatory experiment; ADR-016 is PROPOSED and approves nothing.
