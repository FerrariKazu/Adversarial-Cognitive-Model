# Architectural Inconsistency Register

**Status:** ACTIVE REGISTER · **Version:** 1.1 · **Date:** 2026-11-27
**Change record:** v1.1 — AI-011 resolved (RUNTIME_LIFECYCLE.md decision: option b,
normative reference amended); AI-025 resolution extended (render-time equation
extraction replaces all hard-coded equation copies).
**Scope:** documentation and specification governance only. No inference
algorithm, perception implementation, threshold, or gate verdict is changed by
this register. Normative documents are not edited here; every entry proposes a
resolution that requires the recorded ADR/amendment/schema action and, where
marked, owner approval.

**Classification vocabulary:**

| Class | Meaning |
|---|---|
| CONFIRMED DEFECT | Two or more authorities (spec, schema, or production code) disagree and at least one is wrong as written; a fix is required. |
| AMBIGUITY | A definition is under-specified or stated inconsistently, but no current artifact is provably wrong; a decision is required. |
| DOCUMENTATION DRIFT | A document states something a newer authoritative record has superseded. |
| SCHEMA MISMATCH | Prose contract and JSON Schema (or typed record) encode different shapes. |
| PROVISIONAL DETAIL | A declared-provisional parameter or mechanism whose final form awaits evidence; recorded so it is not mistaken for settled. |

**Authority classes used below:** ARCHIVED v0.4/Amendment 1.1 (byte-verified),
BLUEPRINT (this tree), ADR (accepted), ADR-PROPOSED (awaiting approval),
IMPLEMENTATION (`rhan_atlas/` code), RESEARCH (historical record).

Register ID prefix: `AI-`. Statuses: OPEN / PROPOSED-RESOLUTION / RESOLVED.
No entry is closed by this document alone; closure requires the artifact named
in "Required action" to exist and be verified.

---

## AI-001 — Association loss `L_assoc` defined two incompatible ways

- **Class:** AMBIGUITY (no training code exists yet; both definitions are spec-level).
- **Source locations:** `10_TRAINING/OBJECTIVES_AND_LOSSES.md:7-13,28-29,46-47` (structured global assignment NLL, "not a pairwise classifier"; pairwise BCE only as `L_assoc_aux`); `10_TRAINING/ASSOCIATION_TRAINING.md:14-16` (`L_assoc = BCE(same_entity_score,y) + λ_m max(0, m−(s_neg−s_pos))`); `10_TRAINING/DATA_AND_SUPERVISION.md:68-70` (global assignment target required; pairwise labels may be only auxiliary).
- **Conflicting definitions:** global structured NLL over assignments vs pairwise BCE + margin.
- **Authority class:** BLUEPRINT vs BLUEPRINT.
- **Mathematical consequence:** the two objectives have different optima. A structured assignment NLL scores whole assignments (with entity exclusivity and private slots); a pairwise BCE factorizes over pairs and cannot represent exclusivity. Gradient targets differ, and a model trained on the pairwise form can be optimal while being wrong on the global objective the filter consumes.
- **Production implementation:** none yet (association training is Wave 4; `rhan_atlas/inference/assignment.py` only evaluates supplied features).
- **Current implementation impact:** none; will become blocking at Wave 4 stage 4.
- **Proposed resolution:** `OBJECTIVES_AND_LOSSES.md` wins (it is the loss table the master specification §15 references). Amend `ASSOCIATION_TRAINING.md` to define the pairwise form as `L_assoc_aux` with `λ_m`, `m` tabulated.
- **Required action:** documentation amendment after owner sign-off; no ADR required (does not change architecture).
- **Dependencies:** none.
- **Status:** OPEN.

## AI-002 — VOI sign/order inconsistent across 07; policy "ask iff VOI > 0" not executable as written

- **Class:** CONFIRMED DEFECT (documentation; the decision rule is derived from an incorrectly signed quantity).
- **Source locations:** `07_ADAPTIVE_INTELLIGENCE/VALUE_OF_INFORMATION.md:10-16` (uses `min_d` but orders the terms future-loss − current-loss − cost); `07_ADAPTIVE_INTELLIGENCE/ACTIVE_PERCEPTION.md:20,29` (uses `max_d`, unweighted cost/risk, "Ask only when VOI > 0"); `07_ADAPTIVE_INTELLIGENCE/DECISION_AND_ABSTENTION.md:8` (`argmin_d`); `10_TRAINING/ACTIVE_POLICY_TRAINING.md` (`L_sense` from VOI).
- **Conflicting definitions:** with `L` a loss, an informative candidate observation can only reduce expected decision loss, so `E[L(d*,B_a+)] − E[L(d*,B)] ≤ 0`. `VALUE_OF_INFORMATION.md` as written yields `VOI ≤ 0` for exactly the observations worth requesting, and the rule "ask iff VOI > 0" then never fires for useful observations.
- **Authority class:** BLUEPRINT (three documents disagree).
- **Derivation of the correct convention.** Let `B` be the current posterior, `a` a sensing action with outcome distribution `p(o|B,a)`, `B_a+` the posterior after updating on `o`, and `d*(B) = argmin_d E_{S~B}[L(d,S)]`. Define
  `VOI(a) = E_{o~p(o|B,a)}[ E_{S~B_a+}[L(d*(B_a+),S)] ] − E_{S~B}[L(d*(B),S)]`.
  This is ≤ 0 (expected loss cannot increase in expectation under Bayesian updating for a fixed loss). The actionable quantity is the **expected loss reduction**
  `ΔVOI(a) = −VOI(a) = E_{S~B}[L(d*(B),S)] − E_{o}[E_{S~B_a+}[L(d*(B_a+),S)]] ≥ 0`.
  Request the observation iff `ΔVOI(a) > λ_c·c(a) + λ_r·r(a)` with the weights used consistently, and only when the VOI estimate's interval excludes zero (the `UNCERTAIN` guard already in `VALUE_OF_INFORMATION.md:27-29`). `DECISION_AND_ABSTENTION.md`'s `argmin` is the correct decision form; `ACTIVE_PERCEPTION.md`'s `max_d` must be restated as `argmin` over the same loss. VOC must use the identical `ΔL_decision = current − refined` convention.
- **Production implementation:** none (SS9/SS10 are Wave 7; no policy code exists).
- **Current implementation impact:** none yet; would mis-train `L_sense`/`L_compute` if adopted as written.
- **Proposed resolution:** amend the three 07 documents to the `ΔVOI` convention above, one cost/risk weighting, and the interval guard; restate `ACTIVE_PERCEPTION.md`'s rule as "ask iff ΔVOI exceeds weighted cost".
- **Required action:** documentation amendment (normative 07 text) — flag to owner because 07 is normative; no ADR strictly required but recommended since it changes a decision rule.
- **Dependencies:** none.
- **Status:** OPEN.

## AI-003 — Symbol collisions: `Q_t`, `R`, `λ`

- **Class:** DOCUMENTATION DRIFT / AMBIGUITY.
- **Source locations:** `06_BELIEF_AND_WORLD_MODEL/PREDICTIVE_WORLD_MODEL.md:17` (`Q_t` = scene relations in the transition) vs `:26` (`Q_t` = observation quality in the observation model); `MASTER_SPECIFICATION.md:70` ("Scene relations `Q_ij,t` and evidence dependence `R_g` are distinct"); `06_BELIEF_AND_WORLD_MODEL/UNCERTAINTY_PROPAGATION.md:14,20` (`R` = dependence uncertainty and, in the same file, `H,R` = measurement-noise covariance); `05_PROBABILISTIC_INFERENCE/UKF_AND_CONTINUOUS_STATE.md:35,159` (`λ = α²(n+κ)−n = −1.52` and `λ = ln2/T_half` in one document; "`λ = 0`" at :179 is impossible for the UKF λ).
- **Conflicting definitions:** one symbol, two meanings, sometimes within one document.
- **Authority class:** BLUEPRINT.
- **Consequence:** cross-document misreads; any machine extraction of the equations is impossible without context; the world-model transition conditions on `a_t, context` on the right side but not the left (separate defect, same document).
- **Production implementation:** `rhan_atlas/inference/ukf.py` uses distinct internal names; no runtime impact.
- **Proposed resolution:** rename in prose: scene relations `Q^S_t` (or keep `Q_ij,t` from the master spec), observation quality `κ_t`, dependence `R_g` (keep), measurement noise `Σ_v` (not `R`), UKF spread `λ_u`, damping rate `λ_d`. Also fix the transition's left-hand conditioning.
- **Required action:** normative-document amendment (owner sign-off); no ADR required.
- **Status:** OPEN.

## AI-004 — `NOT_IDENTIFIED` vs `OUT_OF_SCOPE` semantics

- **Class:** AMBIGUITY.
- **Source locations:** `08_CAUSAL_REASONING/INTERVENTION_MODEL.md:26` (distinguishes the two); `08_CAUSAL_REASONING/STRUCTURAL_MODEL_REGISTRY.md:36-37` and `CAUSAL_VALIDATION.md:20` (collapse unregistered/out-of-scope into `NOT_IDENTIFIED`); `19_LIMITATIONS_AND_DEFERRED_CAPABILITIES/UNSUPPORTED_OPERATIONS.md:18-19`.
- **Consequence:** a consumer cannot distinguish "no SCM exists for this query" from "an SCM exists but this query is outside its validated scope"; both currently return the same status, which weakens the abstention semantics.
- **Production implementation:** none (causal layer deferred, Wave 10; no code).
- **Proposed resolution:** keep two statuses; `NOT_IDENTIFIED` = identification fails for a registered SCM; `OUT_OF_SCOPE` = no registered SCM covers the query. One sentence in `STRUCTURAL_MODEL_REGISTRY.md` and `CAUSAL_VALIDATION.md` each.
- **Required action:** documentation amendment; no ADR.
- **Status:** OPEN.

## AI-005 — Fifth memory store (uncertainty/provenance) has no document

- **Class:** DOCUMENTATION DRIFT (structural gap in 09).
- **Source locations:** `MASTER_SPECIFICATION.md:204` and `02_SYSTEM_ARCHITECTURE/SUBSYSTEM_REGISTRY.md:18` (five classes: episodic, semantic, world-state, procedural, **uncertainty/provenance**); `15_IMPLEMENTATION_ROADMAP/WAVE_08_MEMORY.md:7,28`; the `09_MEMORY/` directory contains `CONTINUAL_LEARNING.md` in place of the uncertainty/provenance store.
- **Consequence:** the subsystem registry promises a store that no document defines; continual learning (a process) sits where a store is expected.
- **Production implementation:** none (memory is Wave 8).
- **Proposed resolution:** either add `09_MEMORY/UNCERTAINTY_PROVENANCE_MEMORY.md` (defining what the store holds, keyed by calibration/belief versions) or amend the registry to four stores + continual learning as a process. Owner choice; the register records both.
- **Required action:** new blueprint doc or registry amendment; no ADR.
- **Status:** OPEN.

## AI-006 — Uncertainty prose vs `belief_snapshot.schema.json`

- **Class:** SCHEMA MISMATCH.
- **Source locations:** `06_BELIEF_AND_WORLD_MODEL/UNCERTAINTY_PROPAGATION.md:7-16,23-31` (eight uncertainty types "kept separate"; state uncertainty = `P_e`/particle weights; dependence = a band; "a bare float in a decision record is a schema violation") vs `12_SCHEMAS/belief_snapshot.schema.json:120-129` (four scalar numbers: state/model/calibration/dependence; existence, identity, measurement omitted) vs `12_SCHEMAS/decision.schema.json:29-34` (`posterior` map of bare numbers, bare `expected_loss`).
- **Consequence:** a schema-valid snapshot can omit required uncertainty kinds; the prose reporting contract cannot be expressed in the schema; the decision schema itself violates the prose rule it cites.
- **Production implementation:** `rhan_atlas/contracts/records.py` binds the current schemas (4-scalar shape); `belief/filter.py` emits the 4-scalar record.
- **Proposed resolution:** decide the canonical uncertainty shape (band-or-distribution object per type, or an extensible typed map), then amend the schema and the prose together in one change; until then the prose sentence "a bare float in a decision record is a schema violation" is false and should be reworded to name the fields it applies to.
- **Required action:** schema change + prose amendment, single coordinated change; schema changes are Wave-gated (belief snapshot is consumed by Wave 4) — schedule before Wave 4 to avoid a breaking migration.
- **Status:** OPEN.

## AI-007 — Importance-weight proposal contract: normative uniform proposal vs production posterior proposal (includes the Γ/proposal ambiguity)

- **Class:** CONFIRMED DEFECT (contract not frozen; arithmetic correct on both sides).
- **Source locations (normative):** `05_PROBABILISTIC_INFERENCE/IMPORTANCE_WEIGHTING.md:37-47` (proposal `q_a(a) = 1/K_actual`), `:59-77` (`−log q_a(a) = log K_actual` correction), `:153` ("The assignment correction is exactly `log K_actual`, not `log N_max`"); `05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md:18` (Γ drawn "using the transition prior"); `MASTER_SPECIFICATION.md:145-152` (increment includes `− log q(a,Γ|…)`).
- **Source locations (implementation):** `rhan_atlas/belief/filter.py:555-558,592-605,660-661` — samples one assignment from the **normalized assignment posterior** `q_a(a) = p(a|T)p(z|a)/Z` and sets the particle increment's assignment term to `log Z` (comment: "license to drop Z from the weight"); `rhan_atlas/inference/weights.py:7-12` — docstring still claims the uniform proposal and `log K_actual` correction (code-internal contradiction).
- **Forensic basis:** `14_VALIDATION/WAVE_02_C1_G4_FORENSIC_REPORT.md` §4 — weight audit exact to `2.8e-14`; "the normative document and the implementation describe two different proposals"; consequence: at T=1 every weight is equal, ESS = N exactly, and resampling/MH never activate, whereas the normative uniform proposal would activate them.
- **Derivation (both are valid samplers; the contract must still be single-valued).**
  Target (per particle, fixed T): `π(a,x,c,Γ) = p(a|T)p(x|…,a)p(c|…,a)p(Γ|Γ_prev)·∏ channels · ∏_g φ_g`.
  - Uniform proposal: `q(a,x,c,Γ) = (1/K)·p(x|…)p(c|…)p(Γ|…)` ⇒ `log w += log π − log q = log(π_a/q_a) + (cancelled x,c,Γ terms)` where `π_a/q_a = K·p(a|T)p(z|a)/Z_enum`; the incremental form with the explicit `+log K_actual` correction is what `IMPORTANCE_WEIGHTING.md` v1.1 specifies.
  - Posterior proposal: `q(a,x,c,Γ) = [p(a|T)p(z|a)/Z]·p(x|…)p(c|…)p(Γ|…)` ⇒ `π/q = Z` for the assignment block, so `log w += log Z` and the x, c terms cancel **and the Γ term cancels** because `q_Γ = p(Γ|Γ_prev)`; keeping `+ log p(Γ_t|Γ_{t-1})` in the increment **without** a `− log q_Γ` term (as the normative equation literally reads) double-counts the existence/categorical transition prior unless the proposal is redefined. This resolves the Γ ambiguity mechanically: under the posterior proposal the Γ term must be dropped; under the uniform proposal it must be kept (it cancels only if `q_Γ` is the transition prior, in which case both sides cancel and the equation should say so explicitly).
  - Both target the same posterior; they differ in **variance structure** and in whether resampling/MH ever trigger (posterior proposal at T=1: never; uniform: per the ESS rule).
- **Consequence:** G4 evidence is currently generated under a proposal that the normative document does not describe; ESS/resampling/MH activation semantics differ between the two contracts; the Γ term as written is not the ratio of the stated target and proposal under either reading without an explicit `q_Γ`.
- **Current implementation impact:** `filter.py` behaves per the posterior proposal; `weights.py` docstring and `IMPORTANCE_WEIGHTING.md` describe the uniform one; the 11 C1 tests pass under the posterior proposal.
- **Proposed resolution:** freeze ONE proposal by ADR (the forensic report §11.2 recommends exactly this). Register recommendation: either (a) amend `IMPORTANCE_WEIGHTING.md` to the posterior proposal with `log w = log Z`, drop the cancelled Γ/x/c terms explicitly, and restate the ESS/resampling/MH expectations (T=1 will not exercise them — add a G4 requirement that the contract be exercised by construction, e.g. forced-resampling mode as diagnostic), or (b) restore the uniform proposal in code. Choice belongs to the owner; the mathematics above shows both are consistent once the Γ term is handled.
- **Required action:** ADR (proposal contract) + amendment to `IMPORTANCE_WEIGHTING.md` + `weights.py` docstring fix (documentation-only code change). Thresholds unchanged.
- **Dependencies:** G4 re-run decision (out of scope for this register).
- **Status:** CLOSED (2026-12-04) — owner approved ADR-017 Option A (posterior
  proposal). `IMPORTANCE_WEIGHTING.md` amended to v1.2 (posterior contract,
  `log w = log Z`, Γ term dropped, no `+log K_actual`); `weights.py` docstring
  corrected; no change to `filter.py`. AI-007 resolution recorded here and in
  `VERIFICATION_LOG.md` (G4 final execution preparation pass).

## AI-008 — Two `LOW_DIVERSITY` definitions, and the implementation matches neither exactly

- **Class:** AMBIGUITY.
- **Source locations:** `05_PROBABILISTIC_INFERENCE/FIXED_LAG_SMOOTHING.md:27-29` (unique **ancestors at τ** `< N/10`); `05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md:97-98` and `05_PROBABILISTIC_INFERENCE/RESAMPLING_AND_REJUVENATION.md:86-87` and `APPROXIMATION_AND_FAILURE_SEMANTICS.md:25` (`unique_discrete_histories / N_retained < 0.05`); implementation `rhan_atlas/belief/filter.py:403-406` (`unique_discrete_histories < max(1, int(0.1·N))` — the 0.1 threshold on **histories**, not ancestors).
- **Consequence:** three different degeneracy detectors share one flag name; a consumer cannot know which quantity a `LOW_DIVERSITY` status refers to.
- **Proposed resolution:** name them distinctly (`LOW_ANCESTOR_DIVERSITY` for the smoothing check, `LOW_HISTORY_DIVERSITY` for the set check), fix the threshold in one place, and align `filter.py` to the chosen definition (one-line constant; no algorithm change).
- **Required action:** documentation amendment + trivial code-constant alignment after owner choice.
- **Status:** OPEN.

## AI-009 — G6 identifier collision (synthetic vs real) — resolution PROPOSED, not approved

- **Class:** CONFIRMED DEFECT (naming), resolution pending approval.
- **Source locations:** `15_IMPLEMENTATION_ROADMAP/MASTER_ROADMAP.md` (Wave 4 exit "G6 synthetic"); `14_VALIDATION/ACCEPTANCE_MATRIX.md:15` (G6 = real-data vertical slice, I-01..I-12); `14_VALIDATION/WAVE_04_READINESS_ASSESSMENT.md:95-108,224-225` (documents the collision); `05_PROBABILISTIC_INFERENCE/WAVE_02_C3_SYNTHETIC_G6_ADR.md` (G6-S); **`16_ARCHITECTURE_DECISIONS/ADR_016_G5_SCOPE_RECONCILIATION.md` D-17a (PROPOSED): G6-S (synthetic machinery) vs G6-R (real-data vertical slice, blocked on G5)**.
- **Consequence:** a single identifier names two different acceptance contracts; no frozen synthetic-G6 contract exists, so Wave 4 acceptance evidence is undefined.
- **Production implementation:** n/a.
- **Proposed resolution:** adopt ADR-016 D-17a after approval and retitle all references (`G6-S`, `G6-R`); do not adopt by silence.
- **Required action:** ADR-016 approval (owner) + mechanical renaming pass.
- **Status:** PROPOSED-RESOLUTION (awaiting approval).

## AI-010 — Applied-factor identity ledger: required, absent

- **Class:** CONFIRMED DEFECT (contract requires an artifact that exists nowhere).
- **Source locations:** `05_PROBABILISTIC_INFERENCE/IMPORTANCE_WEIGHTING.md` §3 and `02_SYSTEM_ARCHITECTURE/SYSTEM_CONTRACT.md:28-32` ("factor applied at most once per posterior version; applied IDs in audit ledger"); `12_SCHEMAS/` — no schema; `14_VALIDATION/WAVE_04_READINESS_ASSESSMENT.md:228-229` ("no schema or typed record defines its entries or hash semantics"); `rhan_atlas/` — no ledger module (checked `contracts/`, `belief/`, `audit/`).
- **Consequence:** the once-only factor guarantee is unverifiable at runtime; replay cannot prove it; Wave 4 cannot start without it.
- **Proposed resolution:** new schema `applied_factor_ledger_entry.schema.json` (factor_id, content hash, belief_version, applied_at, replay order) + typed record, as a Wave 4 entry precondition.
- **Required action:** schema + typed record + property test (P-family extension); Wave 4 gate dependency.
- **Status:** OPEN.

## AI-011 — `RUNTIME_LIFECYCLE.md` referenced as normative companion; file does not exist

- **Class:** DOCUMENTATION DRIFT (missing artifact).
- **Source locations:** `05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md:7` ("`RUNTIME_LIFECYCLE.md` is the machine-readable companion; no component may reorder these steps without a new ADR"); referenced from the portal benchmark page. `find` across the repository: the file does not exist anywhere. The role is partially filled by `05_PROBABILISTIC_INFERENCE/WAVE_02_C1_C_CHECKPOINT_MH_SMOOTHER.md` (implementation note for checkpoint/MH/smoothing) and by the `verify_runtime_lifecycle.py` harness; neither is the promised machine-readable lifecycle contract.
- **Determination:** **missing, not misplaced.** It was never materialized; it is not simply renamed (no file with matching content exists under another name).
- **Consequence:** the normative lifecycle order cites an authority that cannot be consulted; the "no reordering without a new ADR" rule has no anchor.
- **Proposed resolution (owner choice):** (a) create `RUNTIME_LIFECYCLE.md` as a machine-readable companion derived from `FL_RBPF_SPECIFICATION.md` §1 plus the C1-C note (content already verified by C1 tests), or (b) amend `FL_RBPF_SPECIFICATION.md` to point at the C1-C note + harness. **Not done silently here** because `FL_RBPF_SPECIFICATION.md` is normative.
- **Required action:** owner-approved doc creation or one-line normative edit.
- **Decision (2026-11-27, documentation-governance pass):** option **(b)** adopted. Rationale: the machine-readable companion role is already fulfilled by two existing, verified artifacts — `05_PROBABILISTIC_INFERENCE/WAVE_02_C1_C_CHECKPOINT_MH_SMOOTHER.md` (checkpoint/MH/smoothing implementation note, C1-verified) and `14_VALIDATION/harness/verify_runtime_lifecycle.py` (executable step-order check); creating a second machine-readable lifecycle file under the RUNTIME_LIFECYCLE name would duplicate a contract with no additional verification power and add a second drift surface. The normative force of the no-reordering rule is unchanged: it now anchors on §1 itself plus the harness, which is stronger than anchoring on a missing file.
- **Action taken:** `FL_RBPF_SPECIFICATION.md` v1.2 amended (§1 companion sentence replaced; equations and step order untouched); this entry records the decision.
- **Status:** RESOLVED (2026-11-27) — decision documented, normative text amended.

## AI-012 — Decision record prose vs `decision.schema.json`

- **Class:** SCHEMA MISMATCH.
- **Source locations:** `12_SCHEMAS/decision.schema.json:18-23` (requires `dependence_sensitivity` with `authoritative_single_posterior: const false`, `abstention_reason`) vs `07_ADAPTIVE_INTELLIGENCE/DECISION_AND_ABSTENTION.md` (prose record omits both fields); `DECISION_AND_ABSTENTION.md:11` constrains decisions by "safety, coverage, and eligibility" — none of the three is defined and none has a schema field; `12_SCHEMAS/decision.schema.json:29-34` uses bare floats for `posterior`/`expected_loss` while `UNCERTAINTY_PROPAGATION.md:29-31` calls bare floats in decision records a schema violation.
- **Consequence:** schema-valid decisions can skip the fields the prose mandates; "coverage/eligibility" are unenforceable.
- **Proposed resolution:** fold the uncertainty-shape decision (AI-006) and this into one schema/prose reconciliation; define coverage and eligibility or drop them from the normative sentence.
- **Required action:** coordinated schema + prose change (Wave-4-gated).
- **Status:** OPEN.

## AI-013 — Calibration trained in stage 8 and stage 15; `L_cal` method varies

- **Class:** AMBIGUITY.
- **Source locations:** `10_TRAINING/TRAINING_ARCHITECTURE.md:23,30` (stage 8 "factor heads + calibration"; stage 15 "temperature/isotonic") vs `10_TRAINING/OBJECTIVES_AND_LOSSES.md:57,98` (`L_cal` = temperature/vector scaling, fit after factor training) vs `10_TRAINING/CALIBRATION.md:13-16` (temperature, vector scaling, isotonic, Dirichlet).
- **Consequence:** unclear which stage owns the calibration artifact; risk of double-fitting and of an unfrozen method list.
- **Proposed resolution:** stage 15 is the sole owner of the frozen artifact; stage 8 fits provisional scale only; enumerate the admissible method set once.
- **Required action:** documentation amendment; no ADR.
- **Status:** OPEN.

## AI-014 — Encoder/head gradient ownership differs between two training documents

- **Class:** DOCUMENTATION DRIFT.
- **Source locations:** `10_TRAINING/TRAINING_ARCHITECTURE.md:37-40` (`L_dependency`, `L_reliability` update "encoder/head parameters") vs `10_TRAINING/OBJECTIVES_AND_LOSSES.md:111-128` ownership table (backbone receives only `L_det/L_assoc/L_scene/L_factor`; reliability head gets outcome labels only; joint-factor head separate).
- **Consequence:** the table is the operative contract; the prose would leak dependence/reliability gradients into shared heads if followed.
- **Proposed resolution:** align `TRAINING_ARCHITECTURE.md` prose to the table.
- **Required action:** documentation amendment; no ADR.
- **Status:** OPEN.

## AI-015 — "Filter mathematics is fixed" vs continual learning "not from a single episode"

- **Class:** AMBIGUITY.
- **Source locations:** `10_TRAINING/TRAINING_ARCHITECTURE.md:7-10` ("The filter's mathematics is fixed; only its model parameters … may be fit by likelihood"); `09_MEMORY/CONTINUAL_LEARNING.md:13` ("Prohibited: updating the FL-RBPF mathematics from a single episode") — the qualifier implies multi-episode updates might be allowed.
- **Consequence:** a reader cannot tell whether the FL-RBPF kernel is immutable or slowly learnable.
- **Proposed resolution:** one sentence in `CONTINUAL_LEARNING.md`: the transition/observation **model parameters** are learnable; the filter algorithm (enumeration, weighting, resampling, MH, checkpoint semantics) is immutable and changes only by ADR.
- **Required action:** documentation amendment; no ADR.
- **Status:** OPEN.

## AI-016 — B&B pruning wording could corrupt the residual certificate

- **Class:** AMBIGUITY (implementation is correct).
- **Source locations:** `05_PROBABILISTIC_INFERENCE/BRANCH_AND_BOUND.md:119` ("never drop a node without adding its bound to either `Z_enum` or `R_closed`") vs `:131` (`Z_enum = B + Σ_{a enumerated} Ω(a)` — exact mass only); implementation `rhan_atlas/inference/branch_bound.py` accounts pruned mass in the closed/frontier residual, never in `Z_enum` (verified by `bb_residual_check.py` at 1e-10 over 60 exhaustive + 48 bounded problems).
- **Consequence:** following the sentence literally would inflate `Z_enum` with an upper bound and invalidate the tail certificate.
- **Proposed resolution:** reword to "…added to `R_closed` (never to `Z_enum`, which holds only exactly enumerated mass)".
- **Required action:** one-sentence documentation amendment; no ADR.
- **Status:** OPEN.

## AI-017 — `same_content` relation used in production but absent from the dependence vocabulary

- **Class:** SCHEMA MISMATCH.
- **Source locations:** production `rhan_atlas/observation/canonical.py:111-136` (records `relation_type="same_content"`, `dependence="unknown"` for decoded-identical/different-acquisition members); `04_OBSERVATION_AND_EVIDENCE/DEPENDENCE_MODEL.md:45-46` (relation enum lacks `same_content`); `12_SCHEMAS/evidence_factor.schema.json` `dependence_class` enum (independent/exact_duplicate/same_acquisition/same_session/same_source/shared_latent/near_duplicate/unknown — no `same_content`); `04_OBSERVATION_AND_EVIDENCE/PROVENANCE_AND_DUPLICATES.md:26` uses it.
- **Consequence:** a relation the runtime emits cannot be represented in the factor schema's dependence class without lossy mapping.
- **Proposed resolution:** add `same_content` to the `DEPENDENCE_MODEL.md` enum and the `evidence_factor` `dependence_class` enum (semantics: decoded-identical payload, different acquisition, dependence unknown — distinct from `exact_duplicate`, which collapses to one witness pre-compilation).
- **Required action:** enum extension in one schema + two prose mentions; schema change is additive (no migration of stored factors needed since factors never carried it).
- **Status:** OPEN.

## AI-018 — Boundary checkpoint "forward filtering only" vs lag-wide MH ordering

- **Class:** AMBIGUITY (mathematical tension, not a proven bug).
- **Source locations:** `05_PROBABILISTIC_INFERENCE/BOUNDARY_CHECKPOINT.md:7-9,31-36` ("normalized **forward filtering** posterior at the oldest epoch … must never be multiplied into the posterior again; do not use the smoothed marginal"); `05_PROBABILISTIC_INFERENCE/RESAMPLING_AND_REJUVENATION.md:39-53` (MH moves reassign detections **at lag epochs including τ**, with target π = lag posterior given factors through t); `05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md:52-66` (checkpoint written after MH, then smoothing reweights with factors in (τ,t]).
- **Tension:** post-MH, the marginal at τ has been shaped by evidence from epochs > τ, so calling it purely "forward filtering" is stronger than the mechanism supports; the subsequent smoothing reweight (factors in (τ,t]) can partially double-count evidence MH already used. The corpus never states that MH excludes τ.
- **Production implementation:** `rhan_atlas/belief/filter.py:331-381` — resample → MH (current-epoch target; retained-lag target implemented, verified on small cases) → checkpoint at τ → smoothing. Matches the documented order; the semantic question is unresolved.
- **Proposed resolution:** owner decision, e.g. (a) document that the checkpoint is "the filtered posterior at τ after rejuvenation moves within the lag" and define the smoothing reweight to exclude epoch-τ factors, or (b) restrict MH reassignment to epochs > τ. Either is a contract choice with G4/G6-S consequences; no code change until decided.
- **Required action:** ADR-recommended clarification; normative edits in 05.
- **Interim position (2026-12-04, G4 final execution preparation):** checkpoint at τ =
  forward-filtering posterior after all evidence through τ, including any valid
  rejuvenation targeting that same posterior; evidence through τ contributes
  exactly once; smoothing reweight accounts for evidence after τ only. This
  resolves the tension by requiring rejuvenation to target the forward posterior
  at τ (not a future-inclusive lag posterior), consistent with production
  (current-epoch target; full-lag disabled). It conflicts with the normative MH
  text in `RESAMPLING_AND_REJUVENATION.md` and `FL_RBPF_SPECIFICATION.md`,
  which define the MH target as the lag posterior through t. Resolution requires
  either (a) amending those docs to restrict the MH target to the forward
  posterior at τ, or (b) restricting MH reassignment to epochs > τ. This is an
  owner choice; it does not block G4 (G4 uses the current-epoch target path).
- **Status:** OPEN — interim position proposed; documentation correction (a)/(b)
  pending owner choice; does not block G4 execution.

## AI-019 — Fixed-lag smoothing reweight under-specified (unexpanded increment; "factor" term of art)

- **Class:** PROVISIONAL DETAIL.
- **Source locations:** `05_PROBABILISTIC_INFERENCE/FIXED_LAG_SMOOTHING.md:15-22` (`log w_{t|τ} = log w_τ + Σ log p(O_u | S_u, …)` with an unexpanded "…"; "Only factors in (τ,t]"); in this corpus "factor" is a term of art for φ_g only (`04/EVIDENCE_FACTOR_MODEL.md:5`), leaving it undefined whether measurement channels (assignment prior, detection, geometry, clutter, existence) enter the reweight.
- **Production implementation:** `rhan_atlas/belief/smoothing.py` implements the reweight from `LagEpochRecord`s; C1-C verification is PARTIAL (T=2 discrete smoothed KL median 0.00625, p95 0.12075; 16 missing exact entities in 80 epoch comparisons — `VERIFICATION_LOG.md:21`).
- **Proposed resolution:** expand the increment term list explicitly in `FIXED_LAG_SMOOTHING.md` to match `smoothing.py`'s per-epoch record contents.
- **Required action:** documentation amendment after the AI-018 decision (they interact).
- **Status:** OPEN.

## AI-020 — Executive architecture flow order and input scope inconsistencies

- **Class:** DOCUMENTATION DRIFT.
- **Source locations:** `02_SYSTEM_ARCHITECTURE/EXECUTIVE_ARCHITECTURE.md:13` (loop reads "SS1 Encoders → SS2 Observation manager"; inputs "RGB / depth / audio / text") vs `02_SYSTEM_ARCHITECTURE/INFORMATION_FLOW.md:9-12` and `SYSTEM_CONTRACT.md:9` (SS2 validates/hashes **before** SS1 encodes; initial profile RGB-only per `RUNTIME_PROFILES.md`, `MULTIMODAL_ARCHITECTURE.md:5-6`); derived snapshot fields (`events`, `conflicts`, `scene_relations`, `uncertainty`) have no declared sole writer in `SUBSYSTEM_REGISTRY.md`.
- **Consequence:** a reader may encode before canonicalizing (the prohibited order) or expect multimodal inputs in the initial profile.
- **Proposed resolution:** fix the diagram order, scope inputs to RGB for profile P1 (multimodal shown as deferred), and add writer rows for the derived snapshot fields (SS7 derives, SS13 audits).
- **Required action:** documentation amendment; no ADR.
- **Status:** OPEN.

## AI-021 — Stale status statements in root and perception documents

- **Class:** DOCUMENTATION DRIFT (resolution scheduled in the same governance pass that creates this register).
- **Source locations and superseding records:**
  - `IMPLEMENTATION_STATUS.md:73,128` ("G3–G9 NOT RUN") — superseded by `ACCEPTANCE_MATRIX.md` v1.4+ (G3 PASS 2026-11-27; G4 FAIL measured, original and post-C1-C) and `VERIFICATION_LOG.md` v2.2 C1–C3 section.
  - `CONSISTENCY_REPORT.md` U-05 row and verdict ("G3–G9 not established", "G3, G4, and G6–G9 remain NOT RUN") — same supersession; U-05 must now read: G3 PASS (protocol), G4 FAIL (measured, thresholds unchanged), G5 NOT RUN, G6–G9 NOT RUN.
  - `MASTER_SPECIFICATION.md` §16 — predates C1; needs a dated status pointer (equations themselves unchanged).
  - `01_REPOSITORY_AUDIT/ARCHITECTURE_GAPS.md:23` ("Missing v0.4 dossier … 0") — superseded by `ARCHITECTURAL_AUTHORITY.md` v1.2 and the SOURCE_AUTHORITY archive (v0.4 byte-verified).
  - `03_PERCEPTION/VISUAL_ENCODER.md:3` and `IMAGE_TO_FACTOR_PIPELINE.md:3` ("unimplemented") — superseded by Wave 3 implementation (measurement subsystem contract-verified; G5 NOT RUN).
  - `14_VALIDATION/WAVE_04_READINESS_ASSESSMENT.md` §8 gate table ("G3 NOT RUN — no UKF implementation") — superseded by C1 execution; the document needs a dated status banner, not a rewrite (it is a historical assessment).
  - `14_VALIDATION/ACCEPTANCE_MATRIX.md` documentation-integration row "G3–G9 | NOT RUN | No change" — contradicts its own G3 row; internal inconsistency.
- **Consequence:** top-level documents assert gate statuses that the validation records refute; the portal (built from these files) amplified the drift.
- **Proposed resolution:** applied in the 2026-11-27 documentation-sync pass: each file gets a dated status snapshot traceable to ACCEPTANCE_MATRIX v1.5 / VERIFICATION_LOG v2.2; historical text is annotated, not deleted.
- **Required action:** this pass (done); future rule: every gate-status statement must cite the ACCEPTANCE_MATRIX version it reflects.
- **Status:** RESOLVED by documentation sync (2026-11-27); recurrence prevented by the new build-time index regeneration + the citation rule above.

## AI-022 — Association birth term placement in the normative cost

- **Class:** AMBIGUITY.
- **Source locations:** `03_PERCEPTION/ENTITY_ASSOCIATION.md:21` (`− log p_birth(z_i)` inside the per-edge detection-to-entity cost alongside `log λ_c`) vs `:30-33` (private birth/clutter slots in the augmented matrix, where birth probability is normally accounted).
- **Consequence:** as written, a detection assigned to an entity appears to pay the birth cost, risking double counting against the private birth alternative; the intended role of the term is not explained.
- **Production implementation:** `rhan_atlas/inference/assignment.py` implements the square R = N+2M matrix with private slots and per-edge costs supplied by the caller; the cost formula is the caller's responsibility — no defect demonstrable in code.
- **Proposed resolution:** restate the cost with the birth term only on the private-birth alternative (or document it as a detection-existence prior with its precise role), verified against the Wave 0.2 oracle.
- **Required action:** normative-doc clarification; no ADR.
- **Status:** OPEN.

## AI-023 — Mask dimension garble in the perception pipeline

- **Class:** DOCUMENTATION DRIFT.
- **Source locations:** `03_PERCEPTION/IMAGE_TO_FACTOR_PIPELINE.md:28` ("mask dim 4×H/4×W/4") vs `03_PERCEPTION/VISUAL_ENCODER.md:26` ("H/4 × W/4 logits per query"); implementation `rhan_atlas/perception/heads.py` and the Wave 3 test (`mask (130,130)` for a 518 px input, per VERIFICATION_LOG Wave 3 table).
- **Proposed resolution:** correct to `H/4 × W/4` per query (64 queries).
- **Required action:** one-line documentation fix (applied in the sync pass).
- **Status:** RESOLVED by documentation sync (2026-11-27).

## AI-024 — Manifest hygiene: volatile `__pycache__` bytecode recorded in MANIFEST.sha256

- **Class:** DOCUMENTATION DRIFT (process defect).
- **Source locations:** `MANIFEST.sha256` entries `./14_VALIDATION/harness/__pycache__/g4_forensics.cpython-310.pyc` and `…/smoother_check.cpython-310.pyc` (regenerated bytecode; any pytest re-run changes them and breaks `sha256sum -c`).
- **Consequence:** manifest verification can fail spuriously; integrity signal diluted.
- **Proposed resolution:** manifest regeneration excludes `__pycache__/` (and `.pytest_cache/`); rule recorded in the snapshot report and applied in the 2026-11-27 regeneration.
- **Required action:** manifest regeneration (performed in this pass).
- **Status:** RESOLVED by manifest regeneration (2026-11-27).

## AI-025 — Portal benchmark page maintained a hard-coded copy of the FL-RBPF specification

- **Class:** DOCUMENTATION DRIFT (presentation layer).
- **Source locations:** `rhan-system-architecture-specification/src/pages/FlRBPFSpec.tsx` (hard-coded `FL_RBPF_CONTENT` string + hard-coded gate/equation constants) vs `05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md` (live normative text).
- **Consequence:** the page could contradict the spec silently (it already shipped a pre-C1 gate snapshot via `generated-docs.ts`).
- **Proposed resolution:** the page now renders the live embedded spec document and derives gate statuses from the embedded `ACCEPTANCE_MATRIX.md` content (single source of truth); diagrams/tables kept only as clearly-labeled illustrations; see the rebuilt page. Extended 2026-11-27 (educational expansion): all equation displays are extracted at render time from the embedded authoritative documents (`AuthoritativeEquation` component) — no hard-coded equation copies remain on the page; derived KaTeX renderings are labelled as derived and always shown alongside the extracted block.
- **Required action:** portal change (performed in this pass).
- **Status:** RESOLVED by portal rebuild (2026-11-27).

---

## Cross-cutting derivation notes

### D.1 — VOI convention (supports AI-002)

For any fixed loss L and Bayes decision d*(B) = argmin_d E_{S~B}[L(d,S)], Bayesian
updating is a martingale and L(d*, ·) evaluated at the posterior is a submartingale
under the optimal-stopping argument (expected loss under the posterior-predictive
update is ≤ current expected loss). Hence E_o[E_{S~B_a+}[L(d*(B_a+),S)]] ≤
E_{S~B}[L(d*(B),S)], so ΔVOI(a) := (current) − (expected posterior) ≥ 0. Any
"VOI" written as future-minus-current is the negative of the actionable quantity;
using it with "ask iff > 0" inverts the policy. The corrected rule with cost:

    request a  ⇔  ΔVOI(a) > λ_c·c(a) + λ_r·r(a)  and  P(ΔVOI(a) > 0) ≥ 1 − δ

with the interval/`UNCERTAIN` guard retained, one weighting convention across
07, and VOC defined with the identical ΔL direction (current − refined).

### D.2 — Assignment proposal identity (supports AI-007)

Let Z = Σ_a p(a|T)p(z|a) over the enumerated set (K assignments). Both contracts
target the same posterior; they differ only in q_a:

1. Uniform: q_a(a) = 1/K. Then π_a/q_a = K·p(a|T)p(z|a)/Z, and the incremental
   log-weight carries `+ log K − log Z`-equivalent structure exactly as
   `IMPORTANCE_WEIGHTING.md` v1.1 writes it (`+log K_actual` correction).
2. Posterior: q_a(a) = p(a|T)p(z|a)/Z. Then π_a/q_a = Z exactly, so
   `log w += log Z` and no K correction appears.

Under (2), prior-sampled blocks (x, c, Γ) cancel because q includes them with
the transition priors; the normative equation's standalone `+ log p(Γ_t|Γ_{t-1})`
is therefore correct **only** under contract (1) with an explicit q_Γ = p(Γ|Γ_prev)
statement, and must be **omitted** under contract (2). As written (no q_Γ), the
normative equation is the ratio of target and proposal under neither contract —
this is the precise sense in which the Γ term is ambiguous, and why the contract
must be frozen by ADR rather than inferred from the implementation.

### D.3 — Support-failure criterion (recorded from the G4 forensic report)

At N particles, a posterior label with probability p has expected count Np and
P(count = 0) = (1−p)^N ≈ e^{−Np}. At N = 512, labels with p ≲ 1/N routinely have
zero count. A "zero support failures" acceptance criterion is therefore only
well-posed for labels above the 1/N floor (or as a coverage criterion); the raw
count is a diagnostic. This does not change any threshold; it records why the
criterion as proposed cannot be met at finite N.

---

## Register maintenance rule

New findings enter with an `AI-` ID, a class, and at least one source location.
Every gate-status or capability claim made anywhere in RHAN-ATLAS must cite the
`ACCEPTANCE_MATRIX.md` version it reflects. A register entry closes only when
the artifact named in "Required action" exists, is verified, and is recorded in
`VERIFICATION_LOG.md`.
