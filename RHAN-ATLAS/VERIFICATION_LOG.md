# Verification Log

**Status:** HISTORICAL · **Version:** 2.7 · **Date:** 2026-11-29

> v2.3 appended the G5 software freeze (F-10…F-13, normative transcription, H-0 pool); v2.4 the
> holdout feasibility investigation; v2.5 the proposed D-14 design amendment. **v2.6 records the
> owner approval of OD-D14-1…6, the H-0 freeze candidate, the high-repetition statistical closure,
> the comparator audit, the all-ten-category development supervision and the evaluator frame-manifest
> resolution. v2.7 records one `MANIFEST.sha256` reconciliation.** Sections from v2.5 and earlier are
> unchanged. No gate status changed.

## Wave 2 C1–C3 verification (2026-11-27)

Scope: C1-A square-root UKF, C1-B particle/weight/resampling/MH mechanics,
C1-C filter lifecycle, checkpoints, and fixed-lag smoothing; C2 G5 feasibility
audit; C3 synthetic-G6 acceptance proposal. No G5 threshold was frozen and no
Wave 4 code or gate claim was made.

Environment: repository root, Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3, pytest
9.0.2, `jsonschema` from `/tmp/rhan_verify_venv/lib/python3.10/site-packages`.

| Check | Result |
|---|---|
| C1-A UKF vs independent dense Kalman | **PASS** — random linear predict/update agreement to 1e-9 mean/covariance and 1e-8 log-likelihood in `tests/test_rhan_atlas_c1_probabilistic.py` |
| C1-B assignment posterior and marginal likelihood | **PASS (unit + exact T=1/T=2 checks)** — every assignment contributes `p(a|T)p(z|a)`; particle weight is `Z = sum_a p(a|T)p(z|a)`; systematic resampling consumes exactly one uniform draw |
| C1-C checkpoint serialization | **PASS (process-restart)** — full particle/history state plus all six PCG64 RNG streams, bit-generator identity, and sampler versions; uninterrupted and resumed runs produce identical particle payloads |
| C1-C MH target | **PASS in supported domain** — current-epoch target is exact; retained-lag target implemented and tested on small G4-style cases; constant-target corruption removed; separate acceptance draw fixed |
| C1-C fixed-lag smoothing | **PARTIAL** — independent exact smoother comparison implemented; T=2 discrete smoothed KL median 0.00625, p95 0.12075; 16 missing exact entities in 80 epoch comparisons |
| C1 focused tests | **11/11 passed** (`tests/test_rhan_atlas_c1_probabilistic.py`) |
| Wave 2 regression | **120/120 passed** (Wave 0 contracts, oracle, Wave 1 contracts, Wave 2 assignment, Wave 2 branch-and-bound, Wave 3 perception, C1) |
| G4 forensic diagnosis | **COMPLETE** — `14_VALIDATION/WAVE_02_C1_G4_FORENSIC_REPORT.md`; weight accounting exact to 2.8e-14, support metric partly artifact, constant MH target was real corruption |
| G3 NEES protocol | **PASS** — 2000 trials, 8 dof; raw mean NEES 7.86633, normalised 0.98329 inside `chi2(8N)/(8N)` 95% CI [0.97821, 1.02203]; coverage 0.9475 inside binomial 95% CI [0.9400, 0.9595] |
| G4 exact FL-RBPF reference | **IMPLEMENTED for T=1/T=2 small discrete cases** — independent dense Kalman reference; exact only where enumeration is exhaustive |
| G4 1000 T=1 cases (original) | **FAIL against proposed thresholds** — per-detection KL median 0.00794, p95 0.07892, p99 0.12690, max 0.28360; full-assignment KL median 0.04244, p95 0.29356; continuous marginal relative error median 0.00882; support failures 1774 (149 above the 1/N floor) |
| G4 200 T=2 cases (original) | **FAIL against proposed thresholds** — per-detection KL median 0.11618, p95 0.88402, p99 1.35333; full-assignment KL median 0.25294, p95 1.83727; continuous marginal relative error median 0.07804; support failures 311 (60 above the 1/N floor) |
| G4 post-C1-C 1000 T=1 cases | **FAIL against unchanged thresholds** — per-detection KL median 0.00856, p95 0.08103, p99 0.14135, max 0.19836; full-assignment KL median 0.03739, p95 0.25520; continuous median 0.00865; support failures 1872 (143 above the 1/N floor); mean SE 0.00088 |
| G4 post-C1-C 200 T=2 cases | **FAIL against unchanged thresholds** — per-detection KL median 0.10893, p95 0.91316, p99 1.36632, max 2.50537; full-assignment KL median 0.23469, p95 1.30908; continuous median 0.07425, p95 1.0; support failures 396 (80 above the 1/N floor); mean SE 0.02397 |
| G4 resource measurement | 8 independent single-threaded batches, 512 particles, 125 T=1 + 25 T=2 each; elapsed 379–397 s per batch on 8 cores; aggregate 1000/200; no threshold or particle-budget change |
| C2 G5 feasibility audit | **COMPLETE** — `14_VALIDATION/WAVE_02_C2_G5_FEASIBILITY_AUDIT.md`; G5 remains `NOT RUN` |
| C3 synthetic-G6 acceptance | **PROPOSED, not a pass** — `05_PROBABILISTIC_INFERENCE/WAVE_02_C3_SYNTHETIC_G6_ADR.md` |
| Committed? | **NO** — all changes are uncommitted |

Interpretation: G3 is a protocol pass. G4 remains a measured, honest failure
against the proposed `median < 0.01`, `p95 < 0.05`, `p99 < 0.10`,
zero-support-failure contract at 512 particles. The post-C1-C rerun does not
rescue it: T=1 assignment KL improved, but T=1 per-detection tails and T=2
support remain above the proposed thresholds. The forensic run shows the weight
accounting is exact, while finite-particle support and the previously constant
MH target explain different parts of the gap. The MH defect is fixed, but the
proposal/document mismatch and the support criterion remain open. G5 remains
`NOT RUN`; no Wave 4 code or gate claim was made.

## Wave 4 entry preflight (2026-11-26)

Scope: read-only preflight against the live roadmap and gate contracts. No Wave
4 code, threshold, dataset, or model change.

| Check | Result |
|---|---|
| Wave 4 dependency resolution | **BLOCKED** — Wave 4 depends on Waves 1–3; Wave 2 exit G3/G4 `NOT RUN`; Wave 3 exit G5 `NOT RUN` |
| G5 as synthetic-G6 waiver | **NO** — synthetic G6 governs Wave 4 acceptance evidence, not entry; program rule forbids starting before the prior gate passes |
| Wave 2 filter surface | **ABSENT** — no UKF, particles, weights, resampling, MH, filter, checkpoint, or smoothing modules |
| Applied-factor ledger | **ABSENT** — no schema or typed record |
| G6 definition | **CONFLICT** — `ACCEPTANCE_MATRIX.md` defines G6 as the real-data vertical slice; Wave 4 names G6 synthetic; no frozen synthetic contract |
| Source authority | **U-01 OPEN** — Amendments 1.2/1.3 missing; all ten priority topics `NOT ASSIGNED` |
| Full Wave 0–3 regression | **189/189 passed** |
| Schema validation | **PASS** — 11/11 schemas, 22 fixtures, META/REF/POS/NEG |
| Manifest integrity | **207/207 OK** after adding this assessment; the untracked, unregistered `rhan-system-architecture-specification/` tree is excluded pending a provenance decision |
| Wave 4 implementation | **NONE** — entry prerequisites not satisfied |
| Gate statuses | **UNCHANGED** — G0–G2 `PASS`; G3, G4, G5, G6–G9 `NOT RUN` |

The smallest valid closure is the Wave 2 filter/UKF remainder followed by G3/G4,
then the G5 real-data evaluation, then a frozen synthetic-G6 contract. Details
and the exact missing surfaces are in
`14_VALIDATION/WAVE_04_READINESS_ASSESSMENT.md`.

## Wave 3 visual perception verification (2026-11-26)

Environment: repository root, Python 3.10, Torch 2.9.1, NumPy 2.2.6,
`jsonschema==4.23.0` on `PYTHONPATH`. No inference model, schema, or existing
Wave 0–2 behavior was changed by Wave 3.

| Check | Result |
|---|---|
| Wave 3 contract/unit/smoke tests | **18/18 passed** |
| Full Wave 0–3 regression | **189/189 passed** |
| Schema validation | **PASS** — 11/11 schemas, 22 fixtures, META/REF/POS/NEG |
| Encoder input/output contract | **PASS** — 64 object queries, scene token `(B,256)`, mask `H/4×W/4` |
| FPN scales | **PASS** — levels 14/28/56 at 4×4/8×8/16×16 for a 56 px test input |
| Objectness semantics | **PASS** — detection probability only; no existence probability or `entity_present` factor |
| Ontology versioning | **PASS** — `visual-ontology-v1`; unknown/older propositions rejected |
| Calibration fit | **PASS** — validation-only, temperature/vector machinery, NLL/Brier/ECE-15/reliability/class ECE, round-trip serialization |
| Factor normalization | **PASS** — categorical log likelihoods exponentiate to 1; binary LLR preserved |
| Neutral certificate | **PASS** — valid certificate accepted; invalid/missing certificate emits no factor |
| Synthetic smoke | **PASS** — RGB → encoder → typed measurement → calibrated factor/geometry; behavior only, not real accuracy |
| DINOv2 checkpoint identity | **PASS** — `dinov2_vitb14_pretrain.pth`, SHA-256 `0b8b82…8c73`, Apache-2.0 |
| Real adapter forward | **PASS** — layers 6/9/12 returned `(1,1369,768)`, grid `(37,37)` at 518 px; CPU load ≈1.37 s, forward ≈1.09 s |
| Full real encoder smoke | **PASS** — 64 detections, scene `(1,256)`, mask `(130,130)`, grid `(37,37)`; CPU wall ≈2.72 s, max RSS ≈1.19 GB |
| G5 acceptance | **NOT RUN** — no trained real heads, frozen thresholds, calibration artifacts, or held-out evaluation |

The encoder never emits a posterior and never performs duplicate canonicalization.
G0–G2 remain unchanged; G3, G4, and G6–G9 remain `NOT RUN`.

## Source-authority and documentation verification (2026-11-26)

| Check | Result |
|---|---|
| v0.4 byte identity | **PASS** — 70,078 bytes, SHA-256 `d11c4869…ab54b9`, `cmp` identical |
| Amendment 1.1 byte identity | **PASS** — 42,274 bytes, SHA-256 `905706…6b05`, `cmp` identical |
| Amendment 1.2 | **MISSING** — no original supplied |
| Amendment 1.3 | **MISSING** — no original supplied |
| Archive hash reconciliation | **PARTIAL** — 2 of 4 archived; actual hashes recorded |
| U-01 | **OPEN** — full source set and ten-topic comparison incomplete |
| Forge Stage1CD byte identity | **NOT RUN — original absent.** No substitute was created. |
| ADR identifiers | **PASS** — 15 unique ADR files, identifiers `ADR-001`–`ADR-015`. |
| ADR index links | **PASS** — 15/15 local links resolve. |
| ADR-004 versus runtime | **PASS** — unversioned decoded-RGB SHA-256 preimage; no scheme field or migration claimed. |
| Stage 1C near-duplicate traceability | **PASS** — exact-repeat tests, dataset leakage adjudication, and certified near-duplicate coverage remain distinct. |
| Source comparison honesty | **PASS** — all ten priority topics remain `NOT ASSIGNED`; none is labelled `CONSISTENT`. |
| Manifest integrity | **206/206 OK** after regeneration. |
| `git diff --check` | **PASS** — clean. |

No missing source was reconstructed. The available sources are archived, but the
clause-level comparison and the missing-amendment mapping remain limitations, not
passes. No reported power value or historical coverage gap was promoted to a gate.

## Wave 2 discrete assignment verification (2026-11-26)

Environment: repository root, Python 3.10, `jsonschema==4.23.0` on
`PYTHONPATH` for the full suite. Wave 2 production modules import no oracle,
SciPy, or NumPy assignment routine.

| Check | Command | Result |
|---|---|---|
| Wave 2 assignment/Murty tests | `python3 -m pytest tests/test_rhan_atlas_wave2_assignment.py -q` | 16/16 passed |
| Wave 2 B&B/dispatch tests | `python3 -m pytest tests/test_rhan_atlas_wave2_branch_bound.py -q` | 12/12 passed |
| Wave 2 adversarial audit tests | `python3 -m pytest tests/test_rhan_atlas_wave2_audit.py -q` | 10/10 passed |
| Zero-mass contract tests | `python3 -m pytest tests/test_rhan_atlas_wave2_zero_mass.py -q` | 7/7 passed |
| Full focused regression | all Wave 0/0.2/1/1.1/2 test files plus audits | 171/171 passed |
| Independent Murty oracle check | `python3 14_VALIDATION/harness/murty_oracle_check.py` | 60 problems, `1e-10` |
| Independent B&B residual check | `python3 14_VALIDATION/harness/bb_residual_check.py` | 60 exhaustive + 48 bounded, `1e-10` |
| Assignment space | `N<=3, M<=4` | `N_max`, feasible identities, and log weights agree with oracle |
| Residual certification | top-K sweep | `R_ub` covers exact omitted mass; tail bound covers exact omitted posterior |
| Schema validation | `/tmp/rhan_verify_venv/bin/python 14_VALIDATION/harness/validate_schemas.py` | 11/11 META/REF/POS/NEG; 22 fixtures |
| Manifest integrity | `sha256sum -c MANIFEST.sha256` | 193/193 OK after documentation update |

Wave 2 implements only discrete assignment representation, Murty, B&B, dispatch,
factor evaluation, and assignment inference results. It does not implement
particle filtering, importance weighting, FL-RBPF, UKF, smoothing, perception,
training, or active perception. G2 is claimed for the discrete-assignment
criteria only; G3–G9 remain `NOT RUN`.

Independent adversarial audit (`14_VALIDATION/WAVE_02_ADVERSARIAL_AUDIT.md`)
found and corrected three defects before this PASS was retained: canonical
Murty top-K settling through equal-mass groups (A-01), silent discard of
conflicting duplicate joint factor IDs (A-02), and B&B pruning that could close
a top-K competitor before the cap was filled (A-03). The independent enumerator,
partition, frontier, bound, factor-identity, and `±1000` log-space checks are in
`tests/test_rhan_atlas_wave2_audit.py`.

The follow-up zero-mass audit (`14_VALIDATION/WAVE_02_ZERO_MASS_AUDIT.md`)
established the structural top-K contract, aligned B&B zero-branch retention,
and added `tests/test_rhan_atlas_wave2_zero_mass.py`. `exhaustive` now explicitly
means structural enumeration completeness; `complete` means posterior-mass
certification. A zero residual can establish the latter without the former.

## Wave 1.1 hardening verification (2026-11-26)

Environment: repository root, system Python 3.10 with the pinned compatible
`jsonschema==4.23.0` on `PYTHONPATH`; canonical schema harness in
`/tmp/rhan_verify_venv` (jsonschema 4.23.0). The schema loader now uses
`Draft202012Validator` explicitly and has no Draft 7 fallback.

| Check | Command | Result |
|---|---|---|
| Draft 2020-12 loader type | Wave 1 contract test | all 11 validators are `Draft202012Validator` |
| All schemas declare required dialect | Wave 1 contract test | 11/11 declare `https://json-schema.org/draft/2020-12/schema` |
| Wrong-dialect fail-closed test | Wave 1 contract test | `SchemaError` before validation |
| Deep immutability | `tests/test_rhan_atlas_wave1_immutability.py` | 9/9 passed |
| Missed-detection semantics | `tests/test_rhan_atlas_wave1_evidence.py` | baseline `log_mass=0.0`, `calibrated=False`, no `p_D`; calibrated helper raises |
| Full focused regression | all Wave 0/0.2/1/1.1 test files | 126/126 passed |
| Schema validation | `/tmp/rhan_verify_venv/bin/python 14_VALIDATION/harness/validate_schemas.py` | 11/11 META/REF/POS/NEG; 22 fixtures |
| Manifest integrity | `sha256sum -c MANIFEST.sha256` | regenerated and verified after documentation update |

Wave 1.1 changes only hardening: strict dialect enforcement, deep immutability
tests, and explicit missed-detection interpretation. No inference component was
added. G0/G1 remain `PASS`; P-04 posterior order invariance and G2–G9 remain
`NOT RUN`.

## Wave 1 foundational runtime verification (2026-11-26)

Environment: repository root, Python 3.10, `jsonschema==4.23.0`,
`Draft202012Validator`.

| Check | Command | Result |
|---|---|---|
| Wave 1 contract tests | `python3 -m pytest tests/test_rhan_atlas_wave1_contracts.py -q` | 38/38 passed |
| Wave 1 observation tests | `python3 -m pytest tests/test_rhan_atlas_wave1_observation.py -q` | 17/17 passed |
| Wave 1 evidence tests | `python3 -m pytest tests/test_rhan_atlas_wave1_evidence.py -q` | 14/14 passed |
| Wave 1 audit tests | `python3 -m pytest tests/test_rhan_atlas_wave1_audit.py -q` | 7/7 passed |
| Wave 1 serialization/config tests | `python3 -m pytest tests/test_rhan_atlas_wave1_serialization_config.py -q` | 16/16 passed |
| Wave 1.1 immutability tests | `python3 -m pytest tests/test_rhan_atlas_wave1_immutability.py -q` | 9/9 passed |
| Prior Wave 0 / 0.2 suites | `python3 -m pytest tests/test_rhan_atlas_wave0_contracts.py tests/test_rhan_atlas_oracle.py -q` | 25/25 passed |
| Schema validation | `/tmp/rhan_verify_venv/bin/python 14_VALIDATION/harness/validate_schemas.py` | 11/11 schemas; 11 POS + 11 NEG fixtures pass |
| Byte-stable record serialization | P-13 in Wave 1 serialization suite | all 11 positive fixtures round-trip to identical canonical bytes |
| Duplicate invariance | P-01/P-02/P-03 | bitwise-identical representatives; same-content relation has dependence `unknown` |
| Neutral factor | P-05 | valid certificate gives exactly `0.0`; invalid certificate uses stated likelihood and flags invalid |
| Audit chain | append/verify/tamper tests | valid chain verifies; tamper and index mismatch fail closed |
| Manifest integrity | `sha256sum -c MANIFEST.sha256` | regenerated and verified after documentation update |

Wave 1 implements contracts, observation management/canonicalization, evidence
data semantics, audit, serialization, and config only. It does not implement
Murty/B&B, importance weighting, particle filtering, FL-RBPF, UKF, perception,
training, or active perception. G1 is claimed only for the Wave 1 foundation
criteria; P-04 posterior order invariance is deferred until a posterior update
exists. G2–G9 remain `NOT RUN`.

## Wave 0 implementation verification (2026-11-26)

| Check | Command | Result |
|---|---|---|
| Wave 0 contract freeze smoke | `python3 -m pytest tests/test_rhan_atlas_wave0_contracts.py -q` | 4/4 passed |
| Package import | `python3 -c "import rhan_atlas; print(rhan_atlas.__version__)"` | 0.1.0 |
| Wave 0.2 oracle tests | `python3 -m pytest tests/test_rhan_atlas_oracle.py -q` | 21/21 passed |
| Oracle exhaustive counts | all `N<=3, M<=4` | matches `N_max` formula |
| Oracle normalization | hand-calculated and extreme-weight cases | probabilities sum to 1; no NaN |
| Oracle resource limits | `N=4` / `M=5` | raises `OracleResourceLimitError` |

## Wave 0.2 exact-enumeration oracle verification (2026-11-26)

Environment: repository root, Python 3 standard library plus `pytest`.

| Check | Command | Result |
|---|---|---|
| Wave 0 contract freeze smoke | `python3 -m pytest tests/test_rhan_atlas_wave0_contracts.py -q` | 4/4 passed |
| Oracle test suite | `python3 -m pytest tests/test_rhan_atlas_oracle.py -q` | 21/21 passed |
| Exhaustive count | all `N<=3, M<=4` | enumeration equals `N_max` formula |
| Hand-calculated `M=2,N=1` | worked Murty example | eight weights/costs match; two MAP ties |
| Entity exclusivity / private slots | property tests | every assignment valid |
| Zero-weight / all-impossible / empty | edge tests | explicit `-inf`, zero probabilities, empty MAP |
| Numerical stability | log weights `±1000` | finite partition, probabilities sum to 1 |
| Marginals | `N=2,M=2` | per-detection probabilities sum to 1 |
| Resource limits | `N=4`, `M=5` | `OracleResourceLimitError` |
| Schema validation | `/tmp/rhan_verify_venv/bin/python 14_VALIDATION/harness/validate_schemas.py` | 11/11 schemas; all META/REF/POS/NEG checks pass |
| Manifest integrity | `sha256sum -c MANIFEST.sha256` | regenerated and verified after documentation update |

## Wave 0.1 verification

Environment: `/tmp/rhan_verify_venv` with `jsonschema==4.23.0`, `numpy`, `scipy`.
All commands were run from `RHAN-ATLAS/`.

| Check | Command | Result |
|---|---|---|
| All 11 schemas parse as JSON | `/tmp/rhan_verify_venv/bin/python 14_VALIDATION/harness/validate_schemas.py` | 11/11 parsed |
| Draft 2020-12 metaschema | same | 11/11 `META OK` |
| Relative `$ref` resolution | same | 11/11 `REF OK` |
| Positive fixtures | same | 11/11 `POS OK` |
| Negative fixtures | same | 11/11 `NEG OK` (each fails as intended) |
| Particle budgets | `/tmp/rhan_verify_venv/bin/python 14_VALIDATION/harness/verify_particle_budgets.py` | PASS; `M_work=150994944` bytes (144.00 MiB) |
| Murty count | `/tmp/rhan_verify_venv/bin/python 14_VALIDATION/harness/verify_murty.py` | PASS; examples 8 and 4 |
| Branch-and-bound residual mass | `/tmp/rhan_verify_venv/bin/python 14_VALIDATION/harness/verify_branch_and_bound.py` | PASS |
| Importance weighting | `/tmp/rhan_verify_venv/bin/python 14_VALIDATION/harness/verify_importance_weighting.py` | PASS; ESS in `[1,N]`, sum=1 |
| UKF weights/damping/QR | `/tmp/rhan_verify_venv/bin/python 14_VALIDATION/harness/ukf_check.py` | PASS; `Wc0=1.9554320988`, `Wmi=0.0771604938` |
| Dependence sensitivity | `/tmp/rhan_verify_venv/bin/python 14_VALIDATION/harness/dependence_check.py` | PASS |
| Runtime lifecycle | `/tmp/rhan_verify_venv/bin/python 14_VALIDATION/harness/verify_runtime_lifecycle.py` | PASS |
| Manifest integrity | `sha256sum -c MANIFEST.sha256` | 188/188 OK |

## What was NOT verified

- Wave 2 implements production Murty and branch-and-bound for discrete
  assignments. It does not implement particle filtering, importance weighting,
  FL-RBPF, UKF, smoothing, perception, training, or active perception.
- G0, G1, and G2 are `PASS` for their declared criteria. P-04 posterior order
  invariance and G3–G9 remain `NOT RUN`.
- Existence-vector enumeration is explicitly unsupported; fixed existence and
  its prior contribution are implemented.
- No calibrated missed-detection model, `p_D`, or visibility-dependent miss
  likelihood is defined. The zero-cost missed-detection value is a structural
  assignment baseline only; `calibrated_missed_detection_log_mass()` fails closed.
- No model was trained, no dataset downloaded, no checkpoint touched.
- The five-view arithmetic is an illustration, not an experiment.
- The missing v0.4 dossier could not be diffed; U-01 remains OPEN.

## Claim discipline

Historical numbers in `17_RESEARCH_TRACEABILITY/` were read from the named
research packages. They are cited, not re-computed. No new significance claim is
made. Stage 1C remains negative; Stage 1D remains conditional; M2 remains
non-confirmatory.

## 2026-11-27 — G5 Stages 2–9 closure preparation

Documentation, reference code and tests only. No acquisition, no training, no holdout access, no G5
execution. G4 remains FAIL; G5 remains NOT RUN.

| Check | Command | Result |
|---|---|---|
| G5-v2 semantics + governance + pipeline + holdout + preregistration + evaluator + audit tests | `PYTHONPATH=".:/tmp/rhan_verify_venv/lib/python3.10/site-packages" python3 -m pytest tests/test_rhan_atlas_g5_v2_semantics_reference.py tests/test_rhan_atlas_governance_authorization.py tests/test_rhan_atlas_annotation_pipeline.py tests/test_rhan_atlas_holdout.py tests/test_rhan_atlas_preregistration_v2.py tests/test_rhan_atlas_g5_v2_evaluation.py tests/test_rhan_atlas_g5_v2_independent_audit.py -q` | **123 passed** (25 + 11 + 18 + 12 + 11 + 13 + 33) |
| Exposure ledger consistency | same run (`test_generated_ledger_matches_the_audited_figures`) | PASS — 1,019 sequences, 8,545 frames, 10 categories, 100 test sequences in Stage 1C, 127 test frames in Stage 1B, `12_104_640` present in pilot and absent from Stage 1C |
| Authorization gate | same run (`test_acquisition_gate_*`, `test_license_or_manifest_does_not_satisfy_the_gate`) | PASS — acquisition blocked without a subject-specific record; licence/data-use records do not satisfy it |
| Frozen preregistration rejects incomplete plans | same run (`tests/test_rhan_atlas_preregistration_v2.py`) | PASS — missing convention, invalid value, unresolved without reason, resolved without n, incomplete analysis plan all rejected |
| Manifest integrity | `cd RHAN-ATLAS && sha256sum -c MANIFEST.sha256` | regenerated this date; see report §11 |

**Still not verified / not run:** any G5 metric, any acquisition, any head training, any holdout
construction or access, any threshold change. Synthetic sensitivity figures are evaluator
illustrations, never G5 evidence. ADR-016 remains PROPOSED and `g5-eval-v2` remains DRAFT.

## 2026-11-27 — G5 critical-path reconciliation

Analysis, reference code and tests only. No acquisition, no training, no holdout construction or
access, no threshold change, no historical record rewritten. G4 remains FAIL; G5 remains NOT RUN;
ADR-016 remains PROPOSED; U-01 remains OPEN; Wave 4 remains BLOCKED.

| Check | Command | Result |
|---|---|---|
| Exposure classification + quarantine + aggregation tests | `PYTHONPATH=".:/tmp/rhan_verify_venv/lib/python3.10/site-packages" python3 -m pytest tests/test_rhan_atlas_exposure_reconciliation.py tests/test_rhan_atlas_g5_aggregation_reconciliation.py -q` | **25 passed** (14 exposure, 11 aggregation) |
| Full G5 focused suite (prior 123 + new 25) | `PYTHONPATH=".:/tmp/rhan_verify_venv/lib/python3.10/site-packages" python3 -m pytest tests/test_rhan_atlas_g5_v2_semantics_reference.py tests/test_rhan_atlas_governance_authorization.py tests/test_rhan_atlas_annotation_pipeline.py tests/test_rhan_atlas_holdout.py tests/test_rhan_atlas_preregistration_v2.py tests/test_rhan_atlas_g5_v2_evaluation.py tests/test_rhan_atlas_g5_v2_independent_audit.py tests/test_rhan_atlas_exposure_reconciliation.py tests/test_rhan_atlas_g5_aggregation_reconciliation.py -q` | **148 passed** |
| Classification artifact | harness rerun `python3 RHAN-ATLAS/14_VALIDATION/harness/build_g5_exposure_classification.py` | 1,019 sequences, 1,019 DEVELOPMENT_EXPLORATORY, **0 confirmatory-eligible**, 2 quarantined; root `279520565da9d5bfd17e966a20117c0c3bbc73516a4879cf14ae48e2707e1ee0`; registry root `2f23afcfa575944964950395c3c8b246c3f0f8c11c919defcceb7d519a387afd` |
| Artifact content root | `verify_classification` in the test run and in the harness | PASS — recomputed root equals stored root; no sequence carries a confirmatory label |
| Aggregation fixtures recomputed | tests `test_fixture_a_*`, `test_fixture_b_flips_the_acceptance_outcome` | PASS — A: pooled 27/28, frame 10/11, sequence 5/6, category-balanced 7/8, spread 11/84; B: Δ 0.2 / 0.2 / 1/15 / 1/15, flip at margin 0.15 |
| Manifest integrity | `cd RHAN-ATLAS && find . -type f ! -name MANIFEST.sha256 ! -path './rhan-system-architecture-specification/*' -print0 \| LC_ALL=C sort -z \| xargs -0 sha256sum > MANIFEST.sha256` then `sha256sum -c MANIFEST.sha256` | regenerated this date; 262/262 OK |

**Correction recorded:** the earlier summary of the Stage 2 sensitivity fixture called the 0.198
spread "pooled vs category-balanced". It is pooled **category-macro** (0.4633) vs **sequence mean**
(0.6612); pooled vs category-balanced on that fixture is 0.0770. Both are now stated in
`G5_AGGREGATION_ESTIMAND_RECONCILIATION.md` §4.

**Still not verified / not run:** any G5 metric, any acquisition, any head training, any holdout
reservation, construction, sealing or access, any label opening, any threshold change. The 316
capacity figure is arithmetic on the Stage 1C split manifest already in the repository, not a fresh
metadata fetch. Synthetic fixtures are never benchmark evidence.

## 2026-11-28 — G5 owner decisions recorded (S-01…S-11, R-01…R-04)

Documentation only. No acquisition, no training, no holdout construction, reservation, sealing or
access, no label opening, no threshold change, no ADR-016 or `g5-eval-v2` edit, no commit. G4 remains
FAIL; G5 remains NOT RUN; U-01 remains OPEN; Wave 4 remains BLOCKED.

| Check | Command | Result |
|---|---|---|
| Decision record completeness | `grep -c "^\*\*Decision:\*\*" RHAN-ATLAS/14_VALIDATION/G5_OWNER_DECISION_RECORD_2026-11-28.md` | 9 `**Decision:**` blocks; S-04 is recorded as an approved principle (§4) and S-06 as a replacement rule set (§6); all 11 identifiers carry a disposition in §0 |
| S-01…S-11 coverage | `grep -o "S-0[1-9]\\|S-1[01]" RHAN-ATLAS/14_VALIDATION/G5_OWNER_DECISION_RECORD_2026-11-28.md` | all 11 identifiers present with a disposition in §0 |
| Refined S-04 recorded | record §4 | PASS — IoU-first sort explicitly not approved; descending-confidence groups, maximum-cardinality one-to-one matching, total-IoU secondary, canonical IDs residual, whole group added to the curve together; four invariance tests required |
| S-03/S-05/S-06 consistency | record §2, §5, §6 | PASS — empty frame retained with FP predictions; entirely GT-free sequence excluded from AP and an integrity failure in confirmatory; frame with ≠64 candidates a contract failure; empty population an error, never a pass |
| Authorization acceptance | record §12 | R-01…R-04 accepted at owner level; registry transcription remains administrative; D-11 not accepted |
| Manifest integrity | `cd RHAN-ATLAS && find . -type f ! -name MANIFEST.sha256 ! -path './rhan-system-architecture-specification/*' -print0 \| LC_ALL=C sort -z \| xargs -0 sha256sum > MANIFEST.sha256` then `sha256sum -c MANIFEST.sha256` | regenerated this date; **264/264 OK**, exit 0 |

**Not implemented by this record:** the approved evaluator changes (S-04 tie-group matching, S-06
fail-closed output contract, S-11 frame manifest) and the S-02/S-03 categorical estimand wiring. They
are authorised but remain prerequisites for preregistration freeze. No test suite was modified or
re-run; no metric is reported.

## 2026-11-28 — G5 approved evaluator semantics implemented and verified

Implementation of the owner decisions recorded in
`14_VALIDATION/G5_OWNER_DECISION_RECORD_2026-11-28.md`. Evaluator conformance only: no acquisition,
no training, no calibration fitting, no holdout construction or access, no G5 run, no threshold
change. G4 remains FAIL; G5 remains NOT RUN; U-01 remains OPEN; Wave 4 remains BLOCKED.

| Area | Change | Test evidence |
|---|---|---|
| S-04 matching | `detection.match_detections` processes descending exact-score groups; within each frame/group it solves maximum-cardinality, then maximum-total-IoU, then canonical-ID bipartite assignment. `detection.ap50` adds a whole tied group at one threshold. The old global IoU-first sort is no longer used. | `tests/test_rhan_atlas_g5_tied_matching_oracle.py` — 47 tests, including a brute-force oracle over 40 random populations, targeted cardinality/IoU/canonical-ID cases, duplicate detections, quantised scores and prediction/GT permutations. |
| S-02 / S-03 | `aggregation.category_balanced_sequence_ap50_report` fixes the category set/sequence population from the manifest assignment, computes per-sequence AP50, averages within category then across categories, excludes and reports GT-free sequences, and raises on empty populations. `ap50` raises on a GT-free population; `sequence_ap50` returns only GT-bearing sequences. | `tests/test_rhan_atlas_g5_approved_contract.py`, `tests/test_rhan_atlas_g5_aggregation_reconciliation.py`, `tests/test_rhan_atlas_g5_v2_semantics_reference.py`. |
| S-05 / S-06 | `g5_contract.check_evaluation_contract` enforces exactly 64 candidates per manifest frame, aborts on recorded inference failures, rejects missing/unknown/duplicate identifiers and GT-free sequences. `evaluate_detection_calibration` raises instead of silently skipping a GT sequence with no candidates or an empty population. | `tests/test_rhan_atlas_g5_approved_contract.py` (64/63/0 candidate cases, missing frame records, inference failure, GT-free sequence, confirmatory calibration coverage). |
| S-11 | `g5_contract.FrameManifest` / `FrameRecord` record `(sequence_id, frame_id, has_ground_truth)` with the canonical JSON/SHA-256 convention; mandatory `frame_id`; bidirectional manifest/candidate/ground-truth coverage, uniqueness, category agreement and optional hash verification. | `tests/test_rhan_atlas_g5_approved_contract.py`; missing/unknown/duplicate frame, empty-frame representation, hash mismatch and category-mismatch cases. |
| S-09 | `G5EvaluationResult` serializes `ap50_acceptance_rule = "rule_a_lcb_gt_margin"` and rejects unknown rules. | `tests/test_rhan_atlas_g5_approved_contract.py`. |

| Check | Command | Result |
|---|---|---|
| Focused G5 suite (11 files) | `PYTHONPATH=".:/tmp/rhan_verify_venv/lib/python3.10/site-packages" python3 -m pytest tests/test_rhan_atlas_g5_v2_semantics_reference.py tests/test_rhan_atlas_governance_authorization.py tests/test_rhan_atlas_annotation_pipeline.py tests/test_rhan_atlas_holdout.py tests/test_rhan_atlas_preregistration_v2.py tests/test_rhan_atlas_g5_v2_evaluation.py tests/test_rhan_atlas_g5_v2_independent_audit.py tests/test_rhan_atlas_exposure_reconciliation.py tests/test_rhan_atlas_g5_aggregation_reconciliation.py tests/test_rhan_atlas_g5_approved_contract.py tests/test_rhan_atlas_g5_tied_matching_oracle.py -q` | **218 passed** |
| Broader `rhan_atlas` regression | `PYTHONPATH=".:/tmp/rhan_verify_venv/lib/python3.10/site-packages" python3 -m pytest tests/test_rhan_atlas_*.py -q` | **418 passed** |
| Independent evaluator audit | included above (`tests/test_rhan_atlas_g5_v2_independent_audit.py`, 33 tests) | PASS |
| Static check | `python3 -m pyflakes rhan_atlas/evaluation/*.py tests/test_rhan_atlas_g5_approved_contract.py tests/test_rhan_atlas_g5_tied_matching_oracle.py` | no findings |
| Manifest integrity | `cd RHAN-ATLAS && find . -type f ! -name MANIFEST.sha256 ! -path './rhan-system-architecture-specification/*' -print0 \| LC_ALL=C sort -z \| xargs -0 sha256sum > MANIFEST.sha256` then `sha256sum -c MANIFEST.sha256` | regenerated this date; **264/264 OK**, exit 0 |

**Stated limitation:** the contract verifies that each frame carries exactly 64 candidate records; it
cannot prove those records were emitted by the head rather than padded upstream. That remains an
inference-pipeline conformance obligation. The matching oracle is exhaustive for small populations;
larger populations rely on the same algorithm plus the permutation and targeted tests. No G5 metric,
holdout access, acquisition or training occurred, so these results are evaluator conformance, never
scientific evidence.

**Full repository suite attempt (2026-11-28):** `pytest tests -q` collected 1,131 tests and produced
**1,058 passed, 60 failed, 13 skipped**. Every failure is outside the evaluation subsystem, in
`test_rhan_atlas_wave1_contracts.py`, `test_rhan_atlas_wave1_evidence.py`,
`test_rhan_atlas_wave1_immutability.py`, `test_rhan_atlas_wave1_observation.py` and
`test_rhan_atlas_wave3_perception.py`. Representative tracebacks show the system `jsonschema` package
lacks `Draft202012Validator`; the contracts layer requires `jsonschema>=4.23` and correctly fails
closed with `SchemaError`. This is an environment/test-dependency gap, not a regression from the
evaluator change: the 218 focused G5 tests and all 418 `test_rhan_atlas_*` tests pass under the same
interpreter, and no evaluation test failed. The full suite was not repaired as part of this task
because doing so would require changing the test environment for unrelated Wave 1/3 modules.

## 2026-11-28 — F-01 resolved: category-balanced paired bootstrap and S-09 one-sided bound

Scope: statistical evaluator correctness only. No acquisition, training, calibration fitting, holdout
access, G5 execution, threshold change or commit. G4 remains FAIL; G5 remains NOT RUN; U-01 remains
OPEN; Wave 4 remains BLOCKED; ADR-016 remains PROPOSED; `g5-eval-v2` remains DRAFT.

| Area | Change | Test evidence |
|---|---|---|
| F-01 estimand | `bootstrap.category_balanced_paired_bootstrap` replaces the pooled sequence bootstrap for AP50: sequences are resampled independently within each category with the observed per-category count, the same indices are applied to both arms, and the two-stage category-balanced paired difference is recomputed per replicate. The point estimate is the S-02 two-stage macro, not the sequence-population mean. | `tests/test_rhan_atlas_g5_category_balanced_bootstrap.py`: unequal category counts (3 vs 2), 10-vs-1 case where the global bootstrap point is 10/11 and the stratified point is 0.5, category composition fixed across replicates. |
| F-01 bound | `lower` is the one-sided 95% lower bound, exactly the 5th percentile of the replicate distribution. `upper` (95th percentile) is a diagnostic only. `confirmatory=True` rejects any resample count other than 1,000 and alpha other than 0.05. | Fifth-percentile equality test; one-sided-vs-two-sided discrimination at the same alpha; strict `LCB > margin` test at equality. |
| Pairing / integration | `aggregation.category_balanced_sequence_ap50_paired_report` evaluates both arms on one ground-truth population and the authoritative assignment, then requires identical scored-sequence, category and exclusion sets. `acceptance.ap50_rule_a_decision` applies Rule A and returns the full S-09 record; `G5EvaluationResult.from_category_balanced_paired_report` computes bootstrap and decision in one path and serializes the record under `ap50_bootstrap`. | Pairing fixture with constant paired differences; different-sequence-population rejection; GT-free sequence excluded before the bootstrap and refused by the raw bootstrap; end-to-end serialization test. |
| Independent verification | The bootstrap is not validated by calling production twice. | Independent two-stage formula; from-scratch reference bootstrap matching the production replicate array exactly; exhaustive enumeration of all 108 replicate populations for a 3-sequence + 2-sequence fixture (every Monte Carlo replicate lies in the exact support; exact mean equals the point estimate); analytic stratified variance `(1/C^2) Σ σ_c^2/n_c` matched within 6%. |

| Check | Command | Result |
|---|---|---|
| New F-01 suite | `PYTHONPATH=".:/tmp/rhan_verify_venv/lib/python3.10/site-packages" python3 -m pytest tests/test_rhan_atlas_g5_category_balanced_bootstrap.py -q` | **23 passed** |
| Focused evaluator regression (8 pre-existing files) | `PYTHONPATH=".:/tmp/rhan_verify_venv/lib/python3.10/site-packages" python3 -m pytest tests/test_rhan_atlas_g5_approved_contract.py tests/test_rhan_atlas_g5_tied_matching_oracle.py tests/test_rhan_atlas_g5_aggregation_reconciliation.py tests/test_rhan_atlas_g5_v2_semantics_reference.py tests/test_rhan_atlas_g5_v2_independent_audit.py tests/test_rhan_atlas_g5_v2_evaluation.py tests/test_rhan_atlas_preregistration_v2.py tests/test_rhan_atlas_oracle.py -q` | **182 passed** |
| Broader `rhan_atlas` run | `PYTHONPATH=".:/tmp/rhan_verify_venv/lib/python3.10/site-packages" python3 -m pytest tests/test_rhan_atlas_*.py -q` | **382 passed, 59 failed** — every failure is the pre-existing Wave 1/3 `ImportError: cannot import name 'Draft202012Validator'` from the system `jsonschema` 3.2.0; no evaluation or bootstrap test failed. Not repaired here (environment/dependency item, F-11). |

**Unresolved conventions:** the owner record fixes replicate count, percentile method, seed, confidence
level, sidedness and bound quantile, but not the PRNG algorithm/draw order or the quantile
interpolation. The implementation records PCG64 via `numpy.random.default_rng(seed)`, one
`integers(0, n_c, size=n_c)` draw per category in sorted order, and `numpy.percentile` linear
interpolation. These must be transcribed or replaced by an owner-recorded choice before the evaluator
hash and preregistration are frozen.

**Not fixed here (remaining audit findings):** F-02 false-PASS serialization, F-03 disableable
confirmatory checks, F-04 optional category assignment in the confirmatory AP entry point, F-05
paired-arm enforcement in `evaluate_confirmatory_ap50`, F-06 residual canonical tie assignment, F-07
multi-frame oracle coverage, F-08 raw-API GT-free omission, F-09 identifier coercion, F-10 genuine
inference provenance, F-11 declared environment, F-12 stale manifest, F-13 evaluator hash manifest,
F-14 `ap50_decision` legacy rule-name normalization. The manifest was not regenerated, so
`MANIFEST.sha256` remains stale relative to the working tree.

## 2026-11-28 — F-02..F-09 and F-14 remediation

Scope: evaluator contract remediation only. No acquisition, training, calibration fitting, holdout
access, G5 execution, threshold change or commit. G4 remains FAIL; G5 remains NOT RUN; U-01 remains
OPEN; Wave 4 remains BLOCKED; ADR-016 remains PROPOSED; `g5-eval-v2` remains DRAFT.

| Finding | Change | Test evidence |
|---|---|---|
| F-02 false-PASS | `G5EvaluationResult.__post_init__` now rejects a supplied `passed` inconsistent with `ci_lower > margin_m` and an unknown rule; `from_category_balanced_paired_report` remains the consistent path. | `test_f02_direct_inconsistent_passed_is_rejected`, `test_f02_serialized_false_pass_cannot_be_forced`. |
| F-03 disableable checks | `check_evaluation_contract` no longer accepts `expected_candidates_per_frame=None` (raises); confirmatory AP/calibration/paired require a non-null `expected_manifest_sha256`. | `test_f03_none_candidate_count_is_rejected`, `test_f03_confirmatory_requires_manifest_hash`. |
| F-04 categories | Confirmatory AP/calibration/paired require `manifest.sequence_categories`; `FrameManifest` validates string keys/values. | `test_f04_confirmatory_rejects_missing_category_assignment`. |
| F-05 paired arms | Added `evaluate_confirmatory_paired_ap50`, which runs the contract on both arms and builds the paired report; differing populations/exclusions raise. | `test_f05_paired_ap_refuses_different_populations`, `test_f05_paired_ap_refuses_mismatched_exclusions`. |
| F-06 tie mask | Residual tie weight changed to a superincreasing negative weight so canonical candidate/GT pairs are preferred; verified `(a,g1),(b,g2)` over `(a,g2),(b,g1)`. | `test_f06_residual_tie_prefers_canonical_candidate_gt_pairing`, `test_f06_matching_is_permutation_invariant_on_tied_group`. |
| F-07 coverage | Added multi-frame non-crossing and exact-tie permutation tests. | `test_f07_multi_frame_matching_does_not_cross_frames`, `test_f07_exact_tie_ap_is_permutation_invariant_across_frames`. |
| F-08 GT-free | Added `strict=True` to `ap50` and `sequence_ap50`, raising on GT-free sequences; default remains diagnostic exclusion. | `test_f08_ap50_strict_rejects_gt_free_sequence`, `test_f08_sequence_ap50_strict_rejects_gt_free_sequence`. |
| F-09 identifiers | `DetectionCandidate`, `GroundTruth`, `FrameRecord`, `_frame_key`, `_record_key`, aggregation and bootstrap reject non-string/empty identifiers instead of coercing. | `test_f09_non_string_identifiers_are_rejected`, `test_f09_str_conversion_is_not_performed`. |
| F-14 naming | `ap50_decision` emits `rule_a_lcb_gt_margin` for the legacy `"lcb"` alias; `CONVENTION_CHOICES` uses the canonical name. | `test_f14_ap50_decision_outputs_canonical_name_for_legacy_alias`. |
| F-01 reconcile | Confirmatory bootstrap/report raise on a missing preregistered category; development exclusions remain reported; PCG64/draw order/linear interpolation recorded in code and results. | `test_f01_missing_category_is_integrity_failure_in_confirmatory`, `test_f01_conventions_are_recorded`. |

| Check | Command | Result |
|---|---|---|
| Remediation suite | `PYTHONPATH=".:/tmp/rhan_verify_venv/lib/python3.10/site-packages" python3 -m pytest tests/test_rhan_atlas_g5_contract_remediation.py -q` | **19 passed** |
| F-01 suite | `... tests/test_rhan_atlas_g5_category_balanced_bootstrap.py -q` | **23 passed** |
| Focused evaluator regression (8 files) | `... tests/test_rhan_atlas_g5_approved_contract.py tests/test_rhan_atlas_g5_tied_matching_oracle.py tests/test_rhan_atlas_g5_aggregation_reconciliation.py tests/test_rhan_atlas_g5_v2_semantics_reference.py tests/test_rhan_atlas_g5_v2_independent_audit.py tests/test_rhan_atlas_g5_v2_evaluation.py tests/test_rhan_atlas_preregistration_v2.py tests/test_rhan_atlas_oracle.py -q` | **182 passed** |
| Broader `rhan_atlas` run | `... tests/test_rhan_atlas_*.py -q` | **401 passed, 59 failed** — all 59 are the pre-existing `Draft202012Validator` environment gap (F-11); no evaluation failure. |

**Remaining limitations:** F-10..F-13 are deliberately out of scope (genuine 64-query provenance, declared 3.10 environment, stale manifest, evaluator hash manifest). The manifest was not regenerated. Gate statuses unchanged.

## 2026-11-28 — F-10 status A and F-11: 64-query provenance contract and declared environment

Scope: evaluator/inference conformance only. No acquisition, training, calibration fitting, holdout
access, G5 execution, threshold change, owner-decision change, G4/Wave 4 change or commit. G4 remains
FAIL; G5 remains NOT RUN; U-01 remains OPEN; Wave 4 remains BLOCKED; ADR-016 remains PROPOSED;
`g5-eval-v2` remains DRAFT.

### F-11 — declared environment (resolved)

The repository declares Python 3.10 and `jsonschema==4.23.0` (with `referencing`) in `pyproject.toml`,
but the system interpreter exposed `jsonschema` 3.2.0 without `Draft202012Validator`, causing 59 Wave
1/3 failures that were unrelated to the evaluator. A clean virtual environment was created at
`/tmp/rhan_f11_venv` using the system Python 3.10.12 with `--system-site-packages` (to reuse the
already-installed scientific stack) and `jsonschema==4.23.0` installed to shadow 3.2.0. No schema
validation, import fallback or test assertion was weakened.

| Component | Version |
|---|---|
| Python | 3.10.12 |
| `jsonschema` | 4.23.0 (`Draft202012Validator` present) |
| `referencing` | 0.37.0 |
| `jsonschema-specifications` | 2025.9.1 |
| `attrs` | 26.1.0 |
| `rpds-py` | 0.30.0 |
| `pytest` | 9.0.2 |
| `numpy` | 2.2.6 |
| `torch` | 2.9.1 |
| `scipy` | 1.15.3 |
| `pandas` | 2.3.3 |
| `Pillow` | 12.2.0 |

Tests were run in an isolated rsync copy (`/tmp/rhan_f11_worktree`, `.git` restored for the git-aware
tests) so the live working tree and checkpoint metadata were not touched. The full suite was split
into six top-level `tests/test_*.py` groups plus `tests/rhan_im/`, each in a fresh process, because a
single 1,194-test process was OOM-killed at 90% after the git-aware checkpoint tests loaded real
models. Summed results across the chunks on the final code: **1,181 passed, 1 failed, 13 skipped**
(1,195 collected; 432 s for the pre-final single-process run before the `.git`-aware rerun). The one failure is
`tests/test_ablation_matrix.py::test_train_command_d_correct_flags`, which also fails in the live tree
under the corrected venv because `checkpoints/rhan_next_ais_hpc_best.pth` is absent; the runner
therefore emits a fallback warning and omits `--target-ckpt`. It is a pre-existing missing-checkpoint
data condition, not an F-10/F-11 regression and not an evaluator failure. The earlier single-process
run that omitted `.git` produced 1,172 passed / 9 failed; the additional 8 failures were git-metadata
tests that pass once `.git` is present (`test_epoch49_checkpoint_integration.py`,
`test_eval_rhan_protocol.py::test_provenance_json_content`, `test_resume_commit_guard.py`).

**F-11 status: resolved for the declared test environment.** The environment is a local verification
environment, not a frozen CI image; its exact package versions are recorded above.

### F-10 — 64-query inference provenance (status A only)

The evaluator can already enforce 64 rows per frame, but it could not show that the rows came from the
detection head rather than upstream padding. `rhan_atlas/inference/provenance.py` adds a fail-closed,
content-addressed provenance contract:

| Element | Implementation |
|---|---|
| Raw artifact | Deterministic NPZ written by `serialization.checkpoint.atomic_write_npz` (fixed timestamp, sorted names, stored). Exactly four C-contiguous little-endian arrays: `objectness_logits` `<f4` (64,), `boxes` `<f4` (64,4) normalized `x1,y1,x2,y2`, `category_logits` `<f4` (64,C), `query_slots` `<i2` (64,) literal 0..63. Row `i` is original query slot `i`; no thresholding, reordering or padding. |
| Content address | Artifact SHA-256 is the SHA-256 of the exact NPZ bytes (`arrays_sha256`); the verifier re-hashes the file bytes, reloads it, and re-hashes the canonical arrays. |
| Decoder | `rhan-query-decoder/v1`: `score = sigmoid(objectness_logits[i])`, raw box, `category = category_names[argmax(category_logits[i])]`. Pinned in `InferenceSpec` and every provenance record/candidate. |
| Run identity | `InferenceSpec.identity_sha256()` binds implementation id/hash, frozen checkpoint hash, canonical config hash, ordered category names and decoder version. `config_sha256()` is canonical JSON. |
| Frame binding | `QueryProvenanceManifest` binds the authoritative `FrameManifest` hash and one `FrameInferenceRecord` per `(sequence_id, frame_id)`; duplicate or missing frame keys fail. |
| Candidate fields | `DetectionCandidate` gained optional `query_slot`, `raw_output_sha256`, `inference_sha256`, `checkpoint_sha256`, `config_sha256`, `decoder_version`, validated when present so existing non-provenanced tests remain valid. `candidates_from_raw` derives exactly 64 candidates with those fields. |
| Confirmatory gate | `evaluate_confirmatory_ap50_provenanced` verifies the whole provenance contract before delegating to the existing confirmatory AP50 path, and requires non-null preregistered frame-manifest and provenance-manifest hashes. |

The verifier rejects: missing/duplicate/out-of-range slots; fewer or more than 64 candidates per frame;
padded candidates; candidates whose frame differs from the frame being checked; wrong checkpoint,
inference, config or decoder version; a modified/missing raw artifact; a candidate whose box, score or
category is not the decoder's output for its slot; a provenance manifest that does not bind the frame
manifest or provenance manifest; missing or extra frame records; and non-canonical raw dtypes/shapes.
It does not accept partial populations.

**Tests:** `tests/test_rhan_atlas_g5_query_provenance.py` (22 tests) includes synthetic raw fixtures
and an independent reference decoder (separate sigmoid/argmax implementation) that reproduces all 64
candidates from the content-addressed artifact. Negative tests cover missing slots, duplicate slots,
padded candidates, cross-frame reassignment, wrong checkpoint/inference/config hashes, modified raw
bytes, candidate/raw mismatch (score and box), decoder mismatch, frame-manifest mismatch, wrong
provenance-manifest hash, missing frame record, missing artifact, extra/missing raw frames, wrong
dtype/shape, and the decoder's slot and category-count guards. `test_provenanced_confirmatory_entry_point_verifies_then_scores` exercises the
gated AP entry point.

**Status A:** contract implemented and synthetically verified. **Status B is not claimed:** no frozen
trained head was executed and no genuine model emission was observed. Content-addressed artifacts and
reproducible derivation are not cryptographic execution attestation; they cannot prove the raw arrays
were produced by running the checkpoint on the source frame or that the declared hashes describe the
code that actually ran. Status B requires an actual frozen checkpoint and an instrumented inference
run, which were out of scope here.

| Check | Command | Result |
|---|---|---|
| New provenance suite | `/tmp/rhan_f11_venv/bin/python -m pytest tests/test_rhan_atlas_g5_query_provenance.py -q` | **22 passed** |
| Broader `rhan_atlas` suite | `/tmp/rhan_f11_venv/bin/python -m pytest tests/test_rhan_atlas_*.py -q` | **482 passed** under the corrected environment (the earlier 422 passed / 59 failed run used the system `jsonschema` 3.2.0 gap above). |
| Full repository suite (chunked, corrected env) | six top-level `tests/test_*.py` groups + `tests/rhan_im/` under `/tmp/rhan_f11_venv/bin/python` | **1,181 passed, 1 failed, 13 skipped** (1,195 collected); sole failure is the pre-existing missing `rhan_next_ais_hpc_best.pth` checkpoint in `test_ablation_matrix.py`. |

**Git status:** no commit. Only the provenance module, the `DetectionCandidate` optional fields, the
provenanced entry point/exports, the new test file and these documentation updates were added; the
pre-existing working-tree modifications were preserved. G5 was not executed; G4 remains FAIL and all
gate statuses are unchanged.

**Remaining F-10 limitations:** the contract must still be wired into the actual production inference
path so that genuine candidates are emitted with these fields; the eval-time artifact directory and
provenance manifest must be frozen alongside the checkpoint and preregistration; and an instrumented
run must produce status B evidence. No claim of cryptographic execution attestation is made.

---

## G5 software freeze (F-10…F-13), normative transcription and H-0 pool — 2026-11-28

**Addendum v2.3.** Sections above are unchanged; this addendum records work done under the
software freeze and adds no gate evidence.

Scope: F-10 production emission path, F-11 test-failure classification, F-12 manifest
reconciliation, F-13 evaluator manifest and preregistration hash fields, the normative
transcription of the approved S-01…S-11 into `g5-eval-v2`, the H-0 holdout candidate pool, and
the exact G4 → G5 dependency. G5 was **not executed**, no holdout was opened, nothing was
trained, no calibration was fitted, and no threshold, estimand or owner decision was changed.

| Check | Result |
|---|---|
| F-10 production emission path | **IMPLEMENTED + TESTED, status A.1 only** — `rhan_atlas/inference/emission.py` (`rhan-query-emitter/v1`) emits 64 candidates per frame through the production encoder/decoder path, attests the implementation sources by SHA-256, and labels the artifact `A1_genuine_emission_unverified_training` |
| F-10 status B (frozen trained head) | **NOT CLAIMED** — no trained detection head (D-10 ungranted), no DINOv2 ViT-B/14 weights in the checkout; the verification run substituted `TinyBackbone`, so the emission is genuine model execution but not a trained-head result |
| F-10 tests | **11 passed** (`tests/test_rhan_atlas_g5_query_emission.py`); with the provenance suite, **33 passed** |
| F-11 pre-existing suite failure | **RESOLVED, not suppressed** — `test_train_command_d_correct_flags` depended on the absent `checkpoints/rhan_next_ais_hpc_best.pth`; the dependency is now explicit via a monkeypatch helper, and `test_train_command_omits_target_ckpt_when_base_checkpoint_is_absent` covers the fallback branch. No checkpoint was fabricated and no assertion was weakened. **17 passed** (`tests/test_ablation_matrix.py`) |
| F-13 evaluator manifest | **BUILT, `UNFROZEN`** — `rhan_atlas/evaluation/evaluator_manifest.py` + `scripts/build_g5_evaluator_manifest.py`; 29 entries (15 evaluator/provenance sources, 12 conformance/oracle tests, dependency lock, `pyproject.toml`); root `0657f33b4577294db8aa9be0a5b084f5b6c0f9f39e46501f4b317ed019406689` after the conformance-test edit below (the pre-edit root was `f72e2843…`); `sha256sum -c` verifies all 29 paths |
| F-13 freeze status | **NOT FROZEN** — `pyproject.toml` is untracked and the dependency/source set is still moving; `frame_manifest_sha256` is null because no confirmatory frame population exists. The preregistration schema requires all four hashes only when a record is frozen. **8 passed** (`tests/test_rhan_atlas_g5_evaluator_manifest.py`) |
| Preregistration schema (F-13 fields) | **EXTENDED** — `MANDATORY_ARTIFACT_HASH_FIELDS` (evaluator manifest, test suite, dependency lock, frame manifest), integer `resample_seed`, and `CONVENTION_CHOICES` for `pcg64` / `per_category_sequential_integers` / `linear`. **14 passed** (`tests/test_rhan_atlas_preregistration_v2.py`) |
| `g5-eval-v2` normative transcription | **DONE as a new document** — `14_VALIDATION/G5_EVALUATION_CONTRACT_V2_NORMATIVE.md` (`g5-eval-v2-normative-2026-11-28`) transcribes S-01…S-11, §4 numerical conventions, §7 freeze fields and a §10 conformance table. `WAVE_03_G5_V2_EVALUATION.md` remains unchanged proposal history; ADR-016 is untouched and still PROPOSED |
| H-0 candidate pool (Workstream B) | **DRAFTED, NOTHING RESERVED** — `rhan_atlas/data/holdout_pool.py` (`h0-category-stratified-canonical-id-v1`), `scripts/build_g5_holdout_pool.py`, artifact `14_VALIDATION/G5_HOLDOUT_POOL_DRAFT.json` root `f6dd96af72f7cf78e7eef66acc410517a14d99bb8b86a136fb9c8357784a8580`. Universe is the authoritative few-view test partition (436 sequences, member hashes recorded), so pools are **316** free (any floor), **194** (≥ 6 distinct frames), **124** (≥ 8). The verifier refuses `reserved`/`sealed`/eligibility claims. **35 passed** (`tests/test_rhan_atlas_g5_holdout_pool.py`) |
| Inventory verification | 36,507 rows, no duplicate `(category, sequence_id)`, no ID reused across categories, splits 31,834 / 2,586 / 2,086 / 1 unknown, and no row asserting 8-frame eligibility without 6-frame eligibility |
| D-14 capacity discrepancy | **RESOLVED — D-14 CONFIRMED** — the local `split_proxy` counts any `*_test*` set list; each category's `set_lists_manyview_test_0.json` holds exactly one sequence that is in no few-view split. That is the constant +1 per category. The authoritative few-view test partition (`set_lists_fewview_test.json` in the `<category>_000.zip` annotation shards, release `co3dv2_231130`) is **436** sequences, **120** exposed, **316** free — D-14 exactly. The ten proxy-only IDs are recorded in the pool artifact; none is exposed; all 120 exposed sequences are in the authoritative partition |
| D-14 viability finding | Bowl is the binding category and has **no spare sequence at any floor**: 10 free at ≥ 3/4/5 frames, 9 at ≥ 6, 4 at ≥ 8, 3 at ≥ 10. So D-14's 10-per-category minimum is cleared by metadata only at floors ≤ 5 and only with zero audit loss; the balanced-design ceiling is 100 sequences (10 per category) at best, against D-14's stated 100–200. D-14 was not reopened and no floor was chosen here |
| Quarantine check | 2 quarantined sequences (`12_104_640`, `120_14058_28338`), both `dev` and already exposed; **0** in the nominal free pool. The check still runs fail-closed on every build |
| Exact G4 → G5 dependency (Workstream C) | **RECORDED** — `14_VALIDATION/G5_CRITICAL_PATH_RECONCILIATION.md` §14: G5 execution does not depend on G4 evidence (`WAVE_03_PERCEPTION.md:19` declares only a Wave 2 interface dependency), but a G5 PASS cannot be *claimed* while G4 fails (`ACCEPTANCE_MATRIX.md` cumulative rule). Neither gate substitutes for the other |
| F-12 manifest reconciliation | **REGENERATED and verified** — `RHAN-ATLAS/MANIFEST.sha256` rebuilt after the documentation changes; `sha256sum -c` reports every entry OK. The 10 entries that previously failed had drifted after the manifest was last built (five `05_PROBABILISTIC_INFERENCE` documents, `G5_OWNER_DECISION_RECORD_2026-11-28.md`, `CONSISTENCY_REPORT.md`, `MASTER_SPECIFICATION.md`, `RHAN-ATLAS_DOCUMENTATION_COMPLETION_REPORT.md`, this log) — stale hashes, not modified content |
| Focused post-repair run | **546 passed** — `tests/test_rhan_atlas_*.py` plus `tests/test_ablation_matrix.py`, including the pool (25 at the time; 35 after the feasibility addendum), preregistration (14), evaluator-manifest (8), emission (11) and ablation (17) files |

### F-12 note: a concurrent edit to the preregistration draft

`G5_PREREGISTRATION_DRAFT.json` arrived with `conventions_approved: true` and an approval citation,
while its `record_canonical_sha256` no longer matched the record and the schema-required
`test_suite_sha256` field had been removed. The owner record approves S-01…S-11 but does **not** fix
the PRNG algorithm, draw order or quantile interpolation (see the F-01 row above), so the approval
claim was false. The draft was restored to `conventions_approved: false`, the missing field was
returned, the record hash recomputed (it matches the value recorded before the edit), and a test now
asserts that the stored hash equals the record's canonical hash.

### What is not verified

No trained-head emission was observed; no near-duplicate audit was performed; no reservation,
sealing or custody step occurred; the evaluator hash is not frozen; the frame floor and the
`manyview_test_0` reserve question are undecided. (The 436/446 offset *is* now explained — see the
feasibility addendum below.) Those are reported as open, not as passes.

**Full suite (chunked, corrected environment):** 1,229 passed, 13 skipped, 1 failed (1,243 collected). Both failing runs are recorded, not hidden. The first failure was the stale preregistration draft hash (repaired in the F-12 note below). The second failure was `test_the_committed_manifest_verifies`, reading an evaluator manifest built before this addendum's conformance test changed; rebuilding F-13 moved its root to `0657f33b…`, `sha256sum -c` verifies 29/29, and `tests/test_rhan_atlas_g5_evaluator_manifest.py` passes 8/8. The 1,229 figure is from that second run, with the draft repair already in place; a third full run was not performed after an artifact-only rebuild.

**Git status:** no commit. Pre-existing working-tree modifications were preserved; F-12 and the
preregistration repair touched only documentation and the draft artifact.

---

## G5 holdout feasibility investigation — 2026-11-28

**Addendum v2.4.** Metadata-only investigation of whether the CO3D v2 test population can support
the approved confirmatory design. No G5 execution, no holdout opened, no data acquired, no model
trained, no calibration fitted, no threshold or owner decision changed, no commit. G4 remains
**FAIL**, G5 remains **NOT RUN**. `ACCEPTANCE_MATRIX.md` is now v1.7.

| Check | Result |
|---|---|
| Test-partition source | **RESOLVED** — authoritative source is `set_lists/set_lists_fewview_test.json` inside each `<category>_000.zip` annotation shard (release `co3dv2_231130`, acquired 2026-11-24); the artifact records the archive path and SHA-256 of the member read for all ten categories |
| The 446 → 436 explanation | **ONE MANY-VIEW SEQUENCE PER CATEGORY** — `set_lists_manyview_test_0.json` holds a single sequence whose ID appears under that file's `train`/`val`/`test` keys and in no few-view split. The inventory's `split_proxy` counted all `*_test*` memberships, producing the constant +1. All ten proxy-only IDs, and their `manyview_test_0` locations, are recorded in the pool artifact |
| Exact set difference | **+10 proxy-only, 0 authoritative-only** — per category exactly one extra proxy ID, no authoritative ID missing from the proxy, so the discrepancy is a superset relation and not a disagreement between two partitions |
| Exposure verification | **120/120** — every exposed test sequence (apple 20, bottle 20, ten others at 10) is in the authoritative partition; none of the ten proxy-only sequences is exposed. Recomputed D-14 values: 436 test / 120 exposed / 316 free |
| H-0 universe | **REBUILT on the authoritative partition** — pools now 316 free / 194 (≥ 6 frames) / 124 (≥ 8), artifact root `f6dd96af…4a8580`, status `DRAFT_UNRESERVED_UNSEALED`. The earlier 326 / 204 / 134 figures are superseded and marked so |
| Frame-threshold analysis | **3 / 4 / 5 / 6 / 8 / 10 / 12 frames** → 316 / 278 / 229 / 194 / 124 / 37 / 1 free sequences. Bowl: 10 / 10 / 10 / 9 / 4 / 3 / 1. Every free sequence has 3–12 annotated frames (median 6; 2,040 frames total) because the few-view protocol lists a sparse sample (median span 153 frames, 145 unlisted) of each capture |
| D-14 feasibility | **100–200 IS UNREACHABLE** — the balanced-design ceiling is 100 sequences at floors ≤ 5 and 90 at ≥ 6; the upper half of D-14's range needs 20 per category, but bowl's entire free population is 10, and bowl has zero margin for any audit exclusion at every floor. Not reopened, not amended |
| Floor recommendation | **PROTOCOL FLOOR (≥ 3) with ≥ 6 as a pre-registered sensitivity analysis**, on protocol and estimand grounds (the frame list defines the evaluation unit; the 6/8-frame floors come from role construction, not from AP50). Options 4, 5, 8, 10 and their consequences are tabled for the owner; none was adopted |
| Near-duplicate audit | **SPECIFIED, NOT RUN** — `14_VALIDATION/G5_NEAR_DUPLICATE_AUDIT_SPEC.md`: 2,040 candidate frames vs 174,098 reference frames from all 1,019 exposed sequences; pHash (4 × 16-bit band blocking, Hamming ≤ 4 confirm / 5–8 review) → DINOv2 ViT-B/14 cosine (≥ 0.95 / 0.90–0.95) → ORB + RANSAC in the review band only; any flagged frame excludes the whole sequence, closed transitively; append-only content-addressed record with `clean`/`excluded` verdicts and no `eligible` claim. Thresholds are provisional and need an owner freeze record after positive/negative calibration |
| Development readiness | **NOT READY** — DINOv2 ViT-B/14 weights absent (only a 25-byte `Zone.Identifier` stub, and it names ViT-S/14); 0 mask files locally (378 unlabelled banana JPEGs across 50 sequences); mask→box rule implemented (`mask-bbox-v1`) but unfrozen and un-runnable without masks; no candidate or comparator training inputs; no calibration inputs; evaluator hash still `UNFROZEN` |
| Tests | **556 passed** — `tests/test_rhan_atlas_*.py` plus `tests/test_ablation_matrix.py`, including the rebuilt pool file (**35 passed**: authoritative-split refusal rules, proxy-only counting, frame-threshold table, artifact drift) |
| Evaluator manifest | **RE-VERIFIED** — rebuilt after the test edit; root unchanged at `0657f33b4577294db8aa9be0a5b084f5b6c0f9f39e46501f4b317ed019406689` (the 12 conformance tests it covers do not include the pool file), `sha256sum -c` 29/29 |
| H-0 freeze | **NOT FROZEN** — the source discrepancy is resolved, but the frame floor, the `manyview_test_0` reserve question and the D-14 amendment are all undecided |

Reproduction:

| Command | Result |
|---|---|
| `/tmp/rhan_f11_venv/bin/python scripts/build_g5_holdout_pool.py` | root `f6dd96af…4a8580`; 316 / 194 / 124 |
| `/tmp/rhan_f11_venv/bin/python scripts/build_g5_holdout_pool.py --check` | root verified |
| `/tmp/rhan_f11_venv/bin/python -m pytest tests/test_rhan_atlas_g5_holdout_pool.py -q` | 35 passed |
| `/tmp/rhan_f11_venv/bin/python -m pytest tests/test_rhan_atlas_*.py tests/test_ablation_matrix.py -q -p no:randomly` | 556 passed |

**What this addendum does not claim:** the holdout is not reserved, sealed, audited or eligible; no
floor was chosen; D-14 was not amended or reopened; no image, mask or label was read; no sequence
was added to any pool; capacity is metadata capacity only.

---

## D-14 design amendment (proposed) — 2026-11-28

**Addendum v2.5.** Design closure for D-14 only: a proposed amendment, six proposed owner
decisions, the sample-size/power methodology, the revised dependency sequence, the R-04
reclassification and a G4-wording correction. **Nothing approved, nothing frozen**, no G5
execution, no holdout reserved/sealed/opened, no audit run, no confirmatory annotation opened, no
model trained, no calibration fitted, no threshold or ADR changed, no commit.
`ACCEPTANCE_MATRIX.md` is now v1.8.

| Check | Result |
|---|---|
| Proposed amendment | **DRAFTED, NOT APPROVED** — `14_VALIDATION/G5_D14_DESIGN_AMENDMENT.md`: amended D-14 wording (source, ≥ 3 primary floor, ≥ 6 sensitivity, ten categories, many-view exclusion, reopened n, stop condition) plus what it does and does not change |
| Proposed owner decisions | **OD-D14-1…OD-D14-6, all PROPOSED** — primary floor ≥ 3; sensitivity ≥ 6; exclude the ten `manyview_test_0` sequences as a documented reserve; retain all ten categories; reopen n = 100–200 / 10–20 per category in favour of unequal per-category counts; explicit stop condition. Recorded as *proposed* in `G5_OWNER_DECISION_RECORD_2026-11-28.md` §16.1 |
| Power methodology | **SPECIFIED** — why pilot variance alone cannot fix n (margin, stratification, exclusion, design effect, transfer); Δ_true = +0.12 / +0.15 / +0.20 against M = +0.10 with Rule A's gap δ = Δ_true − M; unequal-n SE = (1/k)·sqrt(Σ σ_i²/n_i · DE); conservative σ and its upper bound; DE fixed before the calculation; pilot may not choose models or the estimand |
| Planning arithmetic | **REPRODUCED** — the balanced rows match `power.margin_based_sample_size` exactly (619 / 1392 / 99 / 223 / 25 / 56 for the six effect×σ cells). Unequal-design power at the metadata pool (30/40/30/10/38/40/18/40/30/40) is 0.286 / 0.854 / 0.9999 for Δ = +0.12 / +0.15 / +0.20 at σ = 0.30, i.e. balanced-equivalent N = 262; a balanced n = 10 design gives 0.164 / 0.509 / 0.954 |
| D-14 capacity consequence | **UNCHANGED AND STATED** — bowl's 10 free sequences remain the binding constraint; unequal counts improve power over a balanced n = 10 design but cannot rescue Δ_true ≈ +0.12 |
| R-04 reclassification | **PROPOSED** — the institutional-authorization aspect is covered by the professor permission and is removed as a critical-path blocker; custodian appointment, sealing, append-only access ledger, one-shot opening rule, deviation policy and quarantine checks are identified **separately** as genuine prerequisites (H-1…H-4). Custodian still absent, so H-1 still cannot start |
| G4 wording correction | **APPLIED to two documents** — `G5_HOLDOUT_FEASIBILITY_REPORT.md` §8 row 14 and the `ACCEPTANCE_MATRIX.md` G5 row now state that G4 FAIL blocks *claiming* a G5 PASS, not G5 execution. G4 remains **FAIL**; Wave 4 remains **BLOCKED** |
| Documents touched | `G5_D14_DESIGN_AMENDMENT.md` (new); `G5_HOLDOUT_RESERVATION_DRAFT.md`; `G5_HOLDOUT_FEASIBILITY_REPORT.md`; `G5_NEAR_DUPLICATE_AUDIT_SPEC.md` (§10); `G5_CRITICAL_PATH_RECONCILIATION.md` (§3, §10, §11, §15); `G5_OWNER_DECISION_RECORD_2026-11-28.md` (§16); `G5_EXTERNAL_AUTHORIZATION_AUDIT.md` (§3 table, R-04); `ACCEPTANCE_MATRIX.md` v1.8; this log |
| Tests | **539 passed** (`tests/test_rhan_atlas_*.py`), including the pool file unchanged at **35 passed**. **No test was changed and no test was weakened**; the amendment is documentation only. The tests that approval would require (`three_frame` rule, dict-valued per-category n, `unequal_category_power`, stop-condition guard) are listed in §E.2 of the amendment and are **not** written in advance of the decision |
| H-0 | **NOT FROZEN** — the pool artifact (root `f6dd96af…4a8580`) is untouched and floor-agnostic; rule 2 still offers `any`/`six_frame`/`eight_frame` until OD-D14-1/2 are approved |
| Holdout status | **NOT RESERVED · NOT SEALED · NOT AUDITED · NOT ELIGIBLE** — no `confirmatory_holdout` record exists; no image, mask or label of any confirmatory sequence was read |
| `MANIFEST.sha256` | **REGENERATED and verified** — 274 entries, `sha256sum -c` 274/274 OK. The path set differs from the previous manifest by exactly one addition, `./14_VALIDATION/G5_D14_DESIGN_AMENDMENT.md`; the amendment's hash is `aed4aa791dad19db12f69edb2eba21ab129cd9c0456f44fe9a94067233654bab` |

Reproduction:

| Command | Result |
|---|---|
| `/tmp/rhan_f11_venv/bin/python -m pytest tests/test_rhan_atlas_g5_holdout_pool.py -q` | 35 passed |
| `/tmp/rhan_f11_venv/bin/python -m pytest tests/test_rhan_atlas_*.py -q -p no:randomly` | 539 passed |
| `python -c "from rhan_atlas.evaluation.power import margin_based_sample_size"` (six effect×σ cells) | 619 / 1392 / 99 / 223 / 25 / 56, matching the amendment's tables |

**What this addendum does not claim:** no owner decision was approved; no floor was chosen; the ten
many-view sequences remain excluded from the pool but the reserve question is not decided; the
power figures are planning arithmetic on illustrative σ, not measurements; the holdout is not
reserved, sealed, audited or eligible; G4 remains FAIL, G5 remains NOT RUN, U-01 remains OPEN,
Wave 4 remains BLOCKED, ADR-016 remains PROPOSED.

---

## G5 pre-execution milestone — 2026-11-29

**Addendum v2.6.** Records owner approval of the six D-14 design decisions, the H-0 freeze
candidate, a high-repetition statistical closure study, the comparator audit, bounded
all-ten-category development supervision with DINOv2 features, the evaluator frame-manifest
resolution, and the H-1/H-7 artifact separation. No holdout was accessed; no model was trained or
calibrated; no threshold, margin, estimand or category set changed; **no commit**.
`ACCEPTANCE_MATRIX.md` is now v1.9.

| Check | Result |
|---|---|
| OD-D14-1…6 owner approval | **RECORDED** — `G5_OWNER_DECISION_RECORD_2026-11-28.md` §17; exact proposed scope preserved; R-04 reclassification and G4/G5 correction recorded separately. Nothing else frozen |
| H-0 freeze candidate | **PREPARED, UNSIGNED** — `14_VALIDATION/G5_H0_FREEZE_CANDIDATE.json` root `fab2fa6b…1c7aad`; ≥ 3-frame primary (316), ≥ 6-frame sensitivity (194), ten categories, ten many-view reserve excluded; deterministic SHA-256 ranking, seed `20261129`, salt `h0-category-stratified-random-rank-v1`, full ranking digest `86154c44…1c8a`; `verify_h0_freeze_candidate` refuses `frozen: true` |
| H-0 code | **IMPLEMENTED** — `three_frame` eligibility rule and generic `frame_floor` in `holdout_pool.py`; `rhan_atlas/data/holdout_h0.py`; `scripts/build_g5_h0_freeze_candidate.py`; **46 passed** across the pool and H-0 test files (6 new H-0 tests) |
| Pool artifact rebuild | **ROOT `3c0fa98b…0afc`** — adds the `three_frame` pool; counts 316 / 194 / 124 for ≥ 3 / ≥ 6 / ≥ 8; `sha256sum`-style verifier passes |
| Statistical closure | **3,000 outer datasets for type-I, 1,000 for power/reliability, 500 resamples** — results in `G5_D14_POWER_CLOSURE_RESULTS.md` and `.json`; 4 new tests |
| Type-I at Δ = +0.10 | **LIBERAL** — metadata pool 0.0610 [0.0530, 0.0701]; balanced n = 10 0.0633; n = 6 0.0697; n = 4 0.0850; n = 3 **0.1003** [0.0901, 0.1116]; highly unequal 0.0963 |
| Power at Δ = +0.15, σ = 0.30 | **0.869 [0.847, 0.889]** — normal approximation 0.8536; at Δ = +0.12 power is only 0.320 [0.292, 0.350] |
| Normal approximation | **NOT AN UPPER BOUND** — simulated minus normal is +0.034/+0.015/+0.039 at Δ = +0.12/+0.15/+0.20 and σ = 0.30–0.40, and −0.002/−0.004 at σ = 0.20; the earlier bound claim is withdrawn |
| Category-specific variance | **MATTERS** — bowl σ 0.45 / donut σ 0.40 drops Δ = +0.15 power from 0.864 to 0.768 |
| LCB reliability | **n ≈ 10 FOR NOMINAL COVERAGE** — empirical coverage 0.903 (n=3), 0.929 (n=4), 0.914 (n=5), 0.927 (n=6), 0.951 (n=10); n = 3 has full replicate support but under-covers |
| Comparator audit | **ADR-016 CONFORMANT, SCIENTIFICALLY A FLOOR** — prior-only is the designated primary and contract-compatible, but image-independent, so it is a lower bound diagnostic, not a credible localization competitor. `G5_COMPARATOR_AUDIT.md` |
| Proposed image-conditioned comparator | **IMPLEMENTED AS PROPOSAL, NOT PRIMARY, NOT WIRED** — `rhan_atlas/evaluation/image_conditioned_prior.py` (`v0-proposed`), frozen-DINOv2 patch-energy 8×8 grid, exactly 64 candidates/frame, training-free; **4 passed**; explicit shared-backbone limitation recorded |
| Development supervision | **ALL TEN CATEGORIES, BOUNDED** — 30 selected sequences (one per category per train/calibration/pilot), 360 masks, 342 derived boxes, 8,100,245 bytes (cap 6 GiB); `G5_DEV_ACQUISITION_MANIFEST.json` |
| Annotation manifest | **ROOT `ef6a88bc…6609`** — 342 derived boxes, 29 sequences, provenance `derived`, rule `mask-bbox-v1` (still unfrozen); verify passes |
| Split manifest | **ROOT VERIFIED** — sequence-disjoint, roles train/calibration/pilot, known same-object pairs enumerated and verified not to straddle splits, **0 cross-split content duplicates**; one acquired sequence (`254_27367_55531`) had 12 all-zero masks and no usable box, recorded not hidden |
| Frame manifest (development) | **SHA-256 `64adcf22…5d10`**, 342 frames, 29 sequences; verify passes; development-only, never the confirmatory population |
| DINOv2 features | **116 FRAMES, 0 FAILURES** — verified checkpoint `0b8b82f8…8c73`; layer-12 CLS (768) and 64×768 tile-mean features in `<f4` npz; `G5_DEV_FEATURES_MANIFEST.json` |
| DINOv2 local repository | **CLONED INTO PROJECT `.cache/dinov2`** — required because `load_dinov2_vitb14` refuses to download; load and forward pass verified (1369 patches, 37×37 grid) |
| Evaluator frame-manifest dependency | **RESOLVED** — it is a holdout-specific confirmatory manifest, not a missing evaluator artifact and not a development gap; the contract class `FrameManifest` is implemented and tested; `G5_EVALUATOR_FREEZE_CANDIDATE.json` updated |
| Evaluator audit | **387 passed** — `pytest tests/test_rhan_atlas_g5_*.py tests/test_rhan_atlas_holdout*.py tests/test_rhan_atlas_annotation_pipeline.py tests/test_rhan_atlas_preregistration_v2.py tests/test_rhan_atlas_exposure_reconciliation.py`; evaluator manifest 29/29 verified, root unchanged `0657f33b…6689`, status UNFROZEN |
| H-1/H-7 reconciliation | **SEPARATED IN CODE** — `seal_holdout` binds `selection_commitment_sha256`; `record_final_preregistration` records the H-7 hash; `open_holdout` refuses without it; reservation binds the selection commitment. `G5_HOLDOUT_READINESS_STATUS.md`; 17 passed in the holdout/readiness files |
| Holdout status | **NOT RESERVED · NOT AUDITED · NOT SEALED · NOT OPENED** — no custodian, unsigned H-0, no transcribed `confirmatory_holdout` record, H-2 not run on any real holdout |
| What was not done | No confirmatory image/mask/label read; no training or calibration; no H-2 on the real holdout; no margin/estimand/category change; no ADR-016 edit; no commit |

Reproduction:

| Command | Result |
|---|---|
| `PYTHONPATH=. python scripts/build_g5_holdout_pool.py` | root `3c0fa98b…0afc`; 316 / 194 / 124 |
| `PYTHONPATH=. python scripts/build_g5_h0_freeze_candidate.py --check` | root `fab2fa6b…1c7aad` verified |
| `PYTHONPATH=. python scripts/g5_power_closure.py` | type-I, power, variance, allocation, reliability tables |
| `PYTHONPATH=. python scripts/g5_acquire_development_supervision.py --per-split 1 --max-frames 12 --no-images` | 30 sequences, 360 masks, 342 boxes, 8.10 MB |
| `PYTHONPATH=. python scripts/g5_acquire_development_images.py --max-frames 4` | 116 images, 10.19 MB |
| `RHAN_DINOV2_REPO=.cache/dinov2 PYTHONPATH=. python scripts/g5_extract_development_features.py` | 116 frames, 0 failures |
| `PYTHONPATH=. python -m pytest tests/test_rhan_atlas_g5_*.py tests/test_rhan_atlas_holdout*.py tests/test_rhan_atlas_annotation_pipeline.py tests/test_rhan_atlas_preregistration_v2.py tests/test_rhan_atlas_exposure_reconciliation.py -q` | 387 passed |

**What this addendum does not claim:** the 1,017-sequence development pool is not fully acquired
(the bounded 30-sequence sample is); the mask rule is still unfrozen; the image-conditioned
comparator is not approved; the statistical figures are planning values under assumed σ, not
measurements of RHAN; H-0 is not frozen; the holdout is not reserved or sealed; G4 remains FAIL,
G5 remains NOT RUN, U-01 remains OPEN, Wave 4 remains BLOCKED, ADR-016 remains PROPOSED.

---

## Manifest reconciliation — 2026-11-29 (documentation portal pass)

**Addendum v2.7.** Records one integrity reconciliation of `MANIFEST.sha256`. No blueprint
content was changed, no gate status changed, no architecture, ADR, threshold, margin or
category set changed, and **no commit** was made. This entry exists so the reconciliation is
auditable rather than a silent rehash.

| Check | Result |
|---|---|
| State before reconciliation | **309 entries; `sha256sum -c MANIFEST.sha256` reported 4 FAILED** — `14_VALIDATION/G5_HOLDOUT_ACCESS_LOG.md`, `14_VALIDATION/G5_HOLDOUT_CUSTODY_WORKFLOW.md`, `14_VALIDATION/G5_HOLDOUT_RESERVATION_DRAFT.json`, `14_VALIDATION/G5_NEAR_DUPLICATE_AUDIT_SPEC.md`. All four were written by the G5 holdout custody chain **after** the 07:13 regeneration, so the recorded hashes were stale. Each file was inspected before the manifest was touched: the JSON parses, the Markdown files are complete, and the custody wording is internally consistent with `G5_CUSTODY_IDENTITY.json`. Stale hashes, not corruption |
| Manifest hygiene (AI-024) | **RESTORED** — the manifest still carried the two volatile entries `14_VALIDATION/harness/__pycache__/g4_forensics.cpython-310.pyc` and `…/smoother_check.cpython-310.pyc`. Register AI-024 records that manifest regeneration excludes `__pycache__/` and `.pytest_cache/`, because regenerated bytecode breaks `sha256sum -c` on any test run. The 2026-11-29 07:13 regeneration had regressed on that rule; both entries are now excluded again |
| Newly registered artifacts | **7 added** — `14_VALIDATION/G5_CUSTODY_IDENTITY.json`, `G5_EXECUTION_REPORT_2026-11-29.md`, `G5_H1_H2_H3_H4_READINESS_VERIFICATION.md`, `G5_H2_STAGE_ABC_CONTROL_VALIDATION.json`, `G5_HOLDOUT_RESERVATION.json`, `G5_REFERENCE_FRAME_INVENTORY.json`, `G5_REFERENCE_INVENTORY_RECONCILIATION.md`. These were created by the custody chain after the previous regeneration and were therefore uncovered by the integrity record; they are now covered |
| Entry count | **309 → 314** (309 − 2 volatile bytecode entries + 7 newly registered artifacts) |
| Portal tree | **STILL EXCLUDED** — `rhan-system-architecture-specification/` remains outside the manifest scope, as recorded in `README.md`, pending a provenance decision |
| Verification | `sha256sum -c MANIFEST.sha256` → **314/314 OK**, exit 0 |
| Concurrency check | The file set was hashed twice around the regeneration; no file changed between the two passes, so the recorded hashes correspond to one consistent tree state |

**In-flight custody caveat.** The G5 holdout custody chain is in an active transition at the time
of this reconciliation: `G5_CUSTODY_IDENTITY.json` (custodian assigned) and
`G5_HOLDOUT_RESERVATION.json` (executed H-1 selection commitment) were written at 21:27 and
21:28 local time on 2026-11-29, while the narrative documents still describe the earlier
`custodian: null` state. The regenerated manifest is therefore a **point-in-time snapshot at
2026-11-29 22:0x local**, not a statement that the custody chain has closed. A subsequent
mismatch is expected churn, not corruption, until that pass ends and regenerates the manifest as
its final step.

**What this addendum does not claim:** the holdout is not sealed, audited, labelled, opened or
evaluated by this reconciliation; no gate status changed — G4 remains FAIL, G5 remains NOT RUN,
U-01 remains OPEN, Wave 4 remains BLOCKED, ADR-016 remains PROPOSED; the manifest says nothing
about the correctness of any blueprint, only that the recorded bytes are the recorded bytes.

## G4 final execution preparation — ADR-017 closure (2026-12-04)

**Scope:** ADR closure verification and preparation for the definitive G4 rerun.
No threshold, particle budget, or gate verdict changed; no protected data accessed;
no Git commit made.

| Check | Result |
|---|---|
| ADR-017 status | APPROVED (Option A, posterior proposal) — recorded in `16_ARCHITECTURE_DECISIONS/ADR_017_ASSIGNMENT_PROPOSAL_CONTRACT.md` |
| AI-007 status | CLOSED — register entry updated from OPEN to CLOSED (2026-12-04) |
| Normative amendment | `05_PROBABILISTIC_INFERENCE/IMPORTANCE_WEIGHTING.md` v1.1 → v1.2 (posterior contract; Γ term dropped; no `+log K_actual`) |
| Docstring fix | `rhan_atlas/inference/weights.py` docstring corrected to match production |
| Inference code | unchanged (`filter.py` already implements the frozen contract) |
| C1 tests | 11/11 pass (re-verified) |
