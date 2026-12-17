# Wave 4 Readiness Assessment

**Status:** BLOCKED — WAVE 4 NOT STARTED · **Version:** 1.0 · **Date:** 2026-11-26

This assessment was made against the live repository specifications, not against
an earlier archive or a conversation summary. It adds no Wave 4 code, changes no
threshold, and advances no gate. Wave 3 remains a measurement subsystem with
synthetic contract tests; G5 remains `NOT RUN`.

> **Post-C1 update (2026-11-27):** C1-A/C1-B are implemented, C1-C is partial,
> G3 is `PASS`, and G4 is a measured `FAIL` against unchanged thresholds.
> Wave 4 is still blocked by G4 and G5. The historical `NOT RUN` statements
> below record the pre-C1 state, not the current gate status; see
> `ACCEPTANCE_MATRIX.md` and `VERIFICATION_LOG.md` for the live status.

## 1. Live authority read for this assessment

| Document | Live version / status | What it settles |
|---|---|---|
| `15_IMPLEMENTATION_ROADMAP/MASTER_ROADMAP.md` | 1.0 NORMATIVE | Wave dependency edges and exit gates; program rule "no wave starts before the prior gate passes" |
| `15_IMPLEMENTATION_ROADMAP/WAVE_04_EVIDENCE_AND_BELIEF.md` | 1.0 PLANNING TARGET | Wave 4 deliverables, prerequisites, tests, acceptance, rollback |
| `15_IMPLEMENTATION_ROADMAP/WAVE_02_INFERENCE.md` | 1.0 PLANNING TARGET | Wave 2 filter/UKF deliverables and G3/G4 acceptance |
| `15_IMPLEMENTATION_ROADMAP/WAVE_03_PERCEPTION.md` | 1.1 IMPLEMENTED / G5 NOT RUN | Wave 3's explicit interface-only dependency on Wave 2; G5 acceptance |
| `15_IMPLEMENTATION_ROADMAP/WAVE_05_VERTICAL_SLICE.md` | 1.0 PLANNING TARGET | Wave 5 dependency on G0–G4; G6 real-data acceptance |
| `15_IMPLEMENTATION_ROADMAP/CRITICAL_PATH.md` | 1.0 PLANNING TARGET | Wave 2 includes "UKF, filter, checkpoint"; Wave 4 follows |
| `14_VALIDATION/ACCEPTANCE_MATRIX.md` | 1.3 VALIDATION TARGET | Current gate definitions and statuses, including G6 |
| `14_VALIDATION/INTEGRATION_TESTS.md` | 1.0 NORMATIVE | I-01..I-12 definitions |
| `14_VALIDATION/PROBABILISTIC_VALIDATION.md` | 1.0 NORMATIVE | V-01..V-10 definitions and proposed thresholds |
| `04_OBSERVATION_AND_EVIDENCE/` | NORMATIVE docs | Factor, dependence, reliability, conflict semantics |
| `05_PROBABILISTIC_INFERENCE/` | NORMATIVE docs | FL-RBPF lifecycle, target/proposal ratio, UKF, particles, lag |
| `06_BELIEF_AND_WORLD_MODEL/` | NORMATIVE docs | Belief revision, uncertainty reporting, belief state |
| `00_PROJECT_CHARTER/SOURCE_AUTHORITY/` | PARTIAL, U-01 OPEN | v0.4 + Amendment 1.1 archived; 1.2/1.3 absent; comparison incomplete |

An untracked dossier tree, `rhan-system-architecture-specification/` (46 files,
labelled "RHAN-Core 1.0"), is present in the worktree. It is not listed in
`ARCHIVE_INDEX.json`, has no recorded provenance or byte-verification, and is not
referenced by any authority document. It was **not** read as authority and was
**not** used to close U-01. Its content is not the archived v0.4 artifact.

## 2. Entry contract resolution

The live roadmap is dependency-ordered and cumulative:

- Wave 2's exit gate is `G2/G3/G4`. G2 is `PASS`; **G3 and G4 are `NOT RUN`**.
- Wave 3's exit gate is `G5`. **G5 is `NOT RUN`**.
- Wave 4 depends on Waves 1–3 and has no interface-only qualifier.
- The program rule is explicit: *no wave starts before the prior gate passes*.

Wave 3 was allowed to start on "Wave 1 contracts; Wave 2 interfaces (no filter
dependency)". That relaxation is written into the Wave 3 row only. It is not
repeated for Wave 4, whose row names Waves 1–3 without qualification. Extending
that relaxation to Wave 4 would be a roadmap change made to fit missing evidence,
which this assessment does not do.

### Answers to the preflight questions

| Question | Answer | Basis |
|---|---|---|
| Which gates are required for Wave 4 entry? | **G3, G4, G5** (with G0–G2 already passing) | Wave 2 exit is G2/G3/G4; Wave 3 exit is G5; Wave 4 depends on both without relaxation |
| Are G3 and G4 required predecessors, or has the live roadmap changed? | **Required; the roadmap has not changed** | `MASTER_ROADMAP.md` row 2 and `WAVE_02_INFERENCE.md` acceptance still name G3/G4; `ACCEPTANCE_MATRIX.md` records both `NOT RUN` |
| Is G5 a hard prerequisite for synthetic G6? | **Yes, as a Wave 4 entry gate.** "G6 synthetic" describes the evidence Wave 4 may use for its own exit, not a waiver of the Wave 3 exit gate. Separately, a synthetic G6 still needs a filter, which does not exist. | Program rule; Wave 4 dependency row; absent particle/UKF surface |
| Do unresolved source-authority issues block the work? | **Not the proximate blocker; they constrain what may be claimed.** U-01 is OPEN: Amendments 1.2/1.3 are absent and all ten priority topics are `NOT ASSIGNED`. Any Wave 4 implementation would have to label FL-RBPF, weighting, and dependence equations `IMPLEMENTATION DETAIL`/`PROVISIONAL`, never source-`CONSISTENT`. | `ARCHIVE_INDEX.json`; `SPECIFICATION_COMPARISON.md` |

## 3. Live implementation-surface audit

### Present and usable

| Surface | Location | Relevance |
|---|---|---|
| Typed records for `EvidenceFactor`, `EvidenceGroup`, `ConflictRecord`, `BeliefSnapshot`, `LagBoundaryCheckpoint` | `rhan_atlas/contracts/records.py`; `12_SCHEMAS/` | Wave 4 record types exist, but nothing applies or advances them |
| Local factor contribution and neutral-certificate handling | `rhan_atlas/evidence/semantics.py` | Supplies P-05/P-06 semantics for one factor/state |
| Group semantics validation (`unknown` requires sensitivity; unverified joint model rejected) | `rhan_atlas/evidence/semantics.py` | Data-semantic guard only; no sensitivity runner |
| Observation canonicalisation, hashing, audit chain, canonical serialization | `rhan_atlas/{observation,audit,serialization}/` | Reusable foundation for the applied ledger and replay |
| Discrete assignment enumeration (Murty/B&B/dispatch) | `rhan_atlas/inference/` | Can enumerate assignments; does not weight or filter |
| Typed visual measurements and calibrated-factor compiler | `rhan_atlas/perception/` | Can produce factors under an explicit `UNCALIBRATED` status; no trained heads |

### Absent, and required by Wave 4's own deliverables

| Missing surface | Required by | Consequence |
|---|---|---|
| Applied-factor identity ledger (code and schema) | `WAVE_04` deliverable 1; `IMPORTANCE_WEIGHTING.md` §3–§4 | No mechanism yet enforces "apply once" across revisions or replay |
| Particle structure, initialisation, birth/death, 512 populations | `PARTICLE_MODEL.md`; `WAVE_02` deliverables | No object to weight or revise |
| Importance weighting (`log w`, `log K_actual`, channel separation, normalization) | `IMPORTANCE_WEIGHTING.md` | No posterior update exists |
| Systematic resampling and ESS policy | `RESAMPLING_AND_REJUVENATION.md` | No retained population |
| Square-root UKF (8-D, QR-only), checkpoint, fixed-lag smoothing | `UKF_AND_CONTINUOUS_STATE.md`; `BOUNDARY_CHECKPOINT.md`; `FIXED_LAG_SMOOTHING.md` | No continuous state, boundary, or replayable filter state |
| Filter lifecycle, belief versioning, revision/replay | `FL_RBPF_SPECIFICATION.md`; `BELIEF_REVISION.md` | I-02/I-09/I-10 cannot run |
| Dependence sensitivity set (`ρ` candidates, range, invariance) | `DEPENDENCE_MODEL.md` §4 | V-04 cannot run; unknown dependence has no band |
| Conflict detection and retention implementation | `CONFLICT_MODEL.md` | I-06/I-07 cannot run |
| Reliability estimation from valid outcomes | `RELIABILITY_AND_QUALITY.md` | No valid-outcome labels or artifact exist; must stay `unknown` |
| Uncertainty/conflict reporting implementation | `UNCERTAINTY_PROPAGATION.md` | No `{value, type, calibration_version, belief_version, inference_status, limitations[]}` producer |

`14_VALIDATION/harness/ukf_check.py` verifies sigma-point constants and QR
reconstruction, and `verify_importance_weighting.py` verifies normalization on
synthetic log weights. Neither is a UKF, a particle filter, or G3/G4 evidence.
They must not be cited as such.

## 4. Gate-definition conflict that must be resolved before any G6 claim

The live documents do not define one consistent G6:

- `ACCEPTANCE_MATRIX.md` v1.3: **G6 = real-data vertical slice runs; audit replay;
  evidence I-01..I-12; status `NOT RUN`.**
- `MASTER_ROADMAP.md`: Wave 4 exit is "G6 (synthetic)"; Wave 5 exit is
  "G6 (real data)". One identifier is used for two different acceptance events.
- `WAVE_04_EVIDENCE_AND_BELIEF.md` gives only prose: "factor→posterior→conflict→
  decision with audit; unknown dependence band reported; no double count." It
  names no scenario matrix, metric, tolerance, artifact hash, or replay equality
  requirement.

Consequently **there is no complete, frozen synthetic-G6 acceptance contract** in
the live repository. Even with a correct filter, G6 synthetic could not be marked
`PASS` without inventing thresholds — which this task forbids. The conflict also
crosses ownership: Wave 4 acceptance mentions "decision", while decision/abstention
is part of the Wave 5 flow and `I-07` is a decision test.

This is recorded as an unresolved architectural ambiguity, not repaired
unilaterally.

## 5. Smallest valid closure task

Wave 4 cannot be entered by any synthetic fixture that bypasses the missing
predecessors. The smallest valid closure is a **Wave 2/3 closure sequence**, not a
Wave 4 implementation.

### C1 — Complete the Wave 2 filter remainder; close G3 and G4

This is the first task in the smallest valid closure sequence because it is
purely synthetic, needs no dataset or trained model, and produces the exact
interface Wave 4 must consume.

Deliverables, all specified already:

1. `rhan_atlas/inference/ukf.py`: 8-D square-root UKF with `α=0.9`, `β=2`,
   `κ=0`, `λ=-1.52`, `c=2.545584…`; non-negative covariance weights; `qr_lower`
   prediction/update; triangular-solve gain; no Cholesky downdate; damped
   constant-velocity `F(Δt)` with 2.0 s half-life; `Q(Δt)` block diagonal; log
   innovation likelihood with one log-determinant.
2. `rhan_atlas/inference/{particles,weights,resample,mh}.py`: 512 parent/
   candidate/retained particles; `assignment_cap=64`; uniform assignment sampling
   with `q_a = 1/K_actual`; the single `IMPORTANCE_WEIGHTING.md` §2 equation;
   one `logsumexp` normalization per epoch; ESS; one systematic resample below
   `0.5N`; two MH sweeps only when the lag is full and a resample occurred.
3. `rhan_atlas/belief/{filter,checkpoint,smoothing}.py`: normative lifecycle
   order; forward-filtering boundary checkpoint at `τ`; fixed-lag smoothing from
   factors with epoch `> τ` only; immutable belief versions.

Independent acceptance evidence:

- **G3:** compare the UKF against a separately implemented closed-form Kalman
  filter on linear-Gaussian 8-D cases; mean and covariance agreement `≤1e-9`;
  NEES inside the chi-square 95% interval; `F(0)=I`, `λ=0` constant velocity, and
  the damped displacement integral checked analytically. No production call may
  be used as its own reference.
- **G4:** 1,000 synthetic small problems (`N≤3`, `M≤4`) against the existing exact
  enumeration oracle; median posterior KL `< 0.01`; fixed seeds; 512 particles;
  Monte-Carlo error and assignment-tail truncation reported as separate statuses.
- The existing P-04, P-11, P-12, V-07, V-08, and V-10 tests become runnable only
  after this task.

This closes Wave 2. It does **not** authorize Wave 4 and must not be presented as
Wave 4 work.

### C2 — Close G5 on the permitted development data

Train the Wave 3 heads, fit calibration artifacts on validation only, freeze the
already-proposed G5 thresholds unchanged, and run a sequence-level held-out
evaluation on the CO3D development split. Stage 1C test data, Stage 1D
confirmatory data, and new acquisition remain excluded. Synthetic fixtures cannot
substitute for this gate.

### C3 — Freeze a synthetic-G6 acceptance contract

Before any Wave 4 exit claim, resolve the G6 identifier conflict by ADR and define
the synthetic contract explicitly: scenario matrix (independent, dependent,
unknown, contradictory, exact duplicate, legitimate revision, unresolved
uncertainty, zero-support), metrics and tolerances, required artifacts and
hashes, and replay-equality rules. Thresholds must be justified, versioned, and
frozen before evaluation; this assessment deliberately proposes none.

**Entry condition:** C1 + C2 + C3 complete, with G3/G4/G5 recorded `PASS` on
reproducible evidence. Only then may Wave 4 begin.

## 6. Wave 3 boundary preserved

No Wave 4 code was added, so none of the prohibited transitions occurred:

- no untrained head output was represented as validated perception;
- no uncalibrated neural score was converted into a likelihood factor;
- no synthetic factor was presented as real perceptual evidence;
- no sequence-level category label was used as an object-level target;
- no unsupported color or real visibility factor was generated;
- no G5 threshold or evaluation definition was changed;
- G6 was not marked `PASS`, and no synthetic scenario was run or reported.

The Wave 3 implementation remains a measurement subsystem. Its `UNCALIBRATED`
statuses and `G5 NOT RUN` record are unchanged.

## 7. Verification performed for this assessment

| Check | Command / scope | Result |
|---|---|---|
| Full Wave 0–3 regression | `pytest` over the 13 existing RHAN-ATLAS suites | **189/189 passed** |
| Schema harness | `/tmp/rhan_verify_venv/bin/python 14_VALIDATION/harness/validate_schemas.py` | **PASS** — 11/11 schemas, 22 fixtures, META/REF/POS/NEG |
| Manifest before this document | `sha256sum -c MANIFEST.sha256` | **206/206 OK** |
| Manifest after this document | `find . -type f ! -name MANIFEST.sha256 ! -path './rhan-system-architecture-specification/*' -print0 \| LC_ALL=C sort -z \| xargs -0 sha256sum`, then `sha256sum -c` | **207/207 OK**; unregistered dossier tree excluded pending provenance |
| Wave 4 code changes | repository audit | **none** |
| Gate changes | `ACCEPTANCE_MATRIX.md` | **none; G3/G4/G5/G6 remain `NOT RUN`** |

No dataset was accessed, no model was trained, no checkpoint was modified, and no
commit was made.

## 8. Gate-by-gate status

| Gate | Status | Reason |
|---|---|---|
| G0 | `PASS` | Existing Wave 0 evidence only |
| G1 | `PASS` | Existing Wave 1 evidence only; P-04 deferred |
| G2 | `PASS` | Wave 2 discrete assignment only |
| G3 | `NOT RUN` | No UKF implementation; harness checks constants only |
| G4 | `NOT RUN` | No particle filter; no synthetic posterior vs oracle |
| G5 | `NOT RUN` | No trained heads, frozen thresholds, calibration artifacts, or held-out evaluation |
| G6 synthetic | `NOT RUN` | No frozen acceptance contract; prerequisites absent |
| G6 real | `NOT RUN` | Wave 5 not started |
| G7 | `NOT RUN` | Requires calibration and abstention evaluation |
| G8 | `NOT RUN` | Wave 7 not started |
| G9 | `NOT RUN` | Wave 10 not started |

## 9. Unresolved ambiguities and unsupported capabilities

1. **G6 identifier collision** between synthetic (Wave 4) and real-data (Wave 5 /
   `ACCEPTANCE_MATRIX.md`) acceptance, with no frozen synthetic contract.
2. **Decision ownership:** Wave 4 acceptance names a decision output, while the
   end-to-end decision/abstention flow and `I-07` are Wave 5 scope.
3. **Applied-ledger contract absent:** `IMPORTANCE_WEIGHTING.md` requires it, but
   no schema or typed record defines its entries or hash semantics.
4. **Reliability labels absent:** "valid observed outcomes" is defined in prose,
   but no labeled outcome set or artifact exists; reliability must remain
   `unknown` and enter a sensitivity band when Wave 4 eventually starts.
5. **Dependence model needs binary indicators and a verified joint model;** no
   such artifact exists, so unknown dependence cannot yet produce its `ρ` band.
6. **U-01 remains OPEN:** Amendments 1.2/1.3 are missing and all ten priority
   topics remain `NOT ASSIGNED`; no Wave 4 claim may be called source-consistent.
7. **No Wave 4 capability is implemented or claimed.** The only supported
   statement is that Wave 4 entry is blocked and why.
8. **Unregistered authority material:** the untracked
   `rhan-system-architecture-specification/` tree is outside the archive index and
   the recorded manifest scope. It requires an explicit provenance decision
   before it may be cited; no such decision was made here.

No gate was advanced by this document.
