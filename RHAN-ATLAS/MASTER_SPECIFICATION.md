# RHAN-ATLAS Master Specification

**Version:** 1.2 · **Status:** NORMATIVE blueprint · **Date:** 2026-11-27
**Change record:** v1.2 adds the live gate-status pointer (§16) and the
assignment-proposal implementation note (§9); equations unchanged.
**Scope:** the accepted RHAN v0.4 architecture, materialized for implementation.

This document is the entry point. It states the consolidated contract and links
to the detailed, authoritative documents. Where this summary and a detailed
document disagree, the detailed document wins for its scope; a disagreement is a
defect to be recorded in `CONSISTENCY_REPORT.md`.

---

## 1. What RHAN is

RHAN is a single adaptive visual perception system. Neural encoders produce typed
measurements and proposition-scoped likelihoods; a structured probabilistic
engine integrates them with identity, provenance, dependence, uncertainty,
temporal dynamics, conflicts, and existing beliefs. The resulting belief drives
prediction, decision, active sensing, and bounded computation.

It is not a label-per-image network, a recurrent evidence accumulator, or a
multi-view averaging ensemble. See `00_PROJECT_CHARTER/SYSTEM_IDENTITY.md`.

## 2. Authority

1. RHAN Full Vision Architecture v0.4 + Amendments 1.1–1.3 (target contract).
2. This blueprint's ADRs for implementation-level choices.
3. Historical research for constraints and claims.
4. Existing code as evidence of what is implemented, not as authority to change
   the target.

The v0.4 artifact and Amendment 1.1 are now archived byte-for-byte with actual
hashes recorded; Amendments 1.2 and 1.3 remain absent. The ten-topic clause
comparison is not complete, so no source topic is classified as **CONSISTENT** and
U-01 remains OPEN. See `00_PROJECT_CHARTER/ARCHITECTURAL_AUTHORITY.md`,
`SOURCE_AUTHORITY/SPECIFICATION_COMPARISON.md`, and `SOURCE_AUTHORITY/ARCHIVE_INDEX.json`.

## 3. Frozen architectural decisions

- **Inference:** Fixed-Lag Rao-Blackwellized Multi-Hypothesis Particle Filter.
- **Discrete:** particles carry existence and identity hypotheses.
- **Continuous:** per-particle, per-entity square-root UKF, 8-D image-plane state.
- **Categorical:** per-particle categorical posteriors.
- **Association:** Murty k-best for additive assignment; best-first branch-and-bound
  for non-additive joint factors; disjoint partition.
- **Lag:** 30 epochs, capped at 2 s; forward boundary checkpoint.
- **Resampling:** systematic at ESS < N/2, once per batch.
- **Rejuvenation:** two MH sweeps (0.7 reassign / 0.3 swap).
- **Evidence:** proposition-scoped likelihood factors, no universal support weight.
- **Dependence:** explicit relations; unknown → sensitivity band, never assumed
  independent.
- **Adaptation:** separate sensing and computation actions and budgets.
- **Profile:** one fixed RGB camera, 512 particles, bounded budget.

ADRs: `16_ARCHITECTURE_DECISIONS/ADR_INDEX.md`.

## 4. Subsystems

SS1 encoders, SS2 observation manager, SS3 association, SS4 factor compiler,
SS5 dependence, SS6 reliability/uncertainty, SS7 belief engine, SS8 world model,
SS9 active perception, SS10 adaptive computation, SS11 decision, SS12 memory,
SS13 audit. Ownership and interfaces:
`02_SYSTEM_ARCHITECTURE/SUBSYSTEM_REGISTRY.md`, `SYSTEM_CONTRACT.md`.

## 5. Canonical world state

The belief engine is the sole writer of the posterior. `BeliefSnapshot` carries
the filter, smoothed lag, boundary checkpoint, ledger references, conflicts,
uncertainty, and status. `EntitySummary` is a projection, never a second truth.
Scene relations `Q_ij,t` and evidence dependence `R_g` are distinct.
See `02_SYSTEM_ARCHITECTURE/CANONICAL_WORLD_STATE.md`.

## 6. Observation and duplicates

`ObservationRecord` is immutable, with payload hash, canonical content hash,
acquisition id, timestamps, source, sensor, session, modality, camera, quality,
reliability, provenance confidence, encoder version, relationships, and explicit
unknowns.

Exact duplicate semantics (ADR-004):
- payload equality + same acquisition id → retransmission → one witness;
- decoded-RGB equality + different acquisition id → two records, dependence
  unknown, not merged;
- near duplicates → probabilistic relation only, never exact identity.

`content_sha256` currently uses an **unversioned** decoded-RGB SHA-256 preimage.
No scheme identifier is stored, and no migration is defined. Forge’s versioned-hash
semantics were not located; U-10 remains open (ADR-004). Details: `04_OBSERVATION_AND_EVIDENCE/OBSERVATION_SCHEMA.md`,
`PROVENANCE_AND_DUPLICATES.md`.

## 7. Evidence

For group `g`:

```
φ_g(x) = p_θ(E_g | x_scope(g), M_g)
ℓ_g = log p(E_g|H=1,M_g) - log p(E_g|H=0,M_g)      (binary)
```

Multi-state propositions retain the full likelihood vector. Factors carry
calibration version, quality, reliability, informativeness, source, acquisition,
dependence class, neutral/certificate. A factor is applied once per belief
version. Certified neutral contributes exactly zero. See
`04_OBSERVATION_AND_EVIDENCE/EVIDENCE_FACTOR_MODEL.md`.

Reliability, quality, and informativeness are separate. A reference-model error is
not a reliability label. See `RELIABILITY_AND_QUALITY.md`.

## 8. Dependence

Relation types: exact duplicate, same acquisition, same session, same source,
shared latent, near duplicate, unknown. Verified relations use a joint likelihood;
unknown relations use a sensitivity band. Predictive validation does not identify
a mechanism. See `04_OBSERVATION_AND_EVIDENCE/DEPENDENCE_MODEL.md`, ADR-009.

## 9. FL-RBPF (core equations)

Particle:

```
P^{(k)} = (w^{(k)}, d^{(k)}_{t-L+1:t}, Γ^{(k)}_{t-L+1:t}, G_open^{(k)})
ξ_e,t^{(k)} ∈ {0,1};  T_t^{(k)} = {e : ξ_e,t^{(k)}=1}
```

Joint model:

```
p(S_{1:T},A_{1:T},O_{1:T}) =
 p(S_1) ∏ p(S_t|S_{t-1}) ∏ p(A_t|S_t) ∏ p(O_t|S_t,A_t,R_t,M_t)
```

Assignment count:

```
N_max = Σ_{q=0..min(M,N)} C(M,q) (N)_q 2^{M-q}
```

Residual bound:

```
R_ub = (N_max - K) Ω_{K+1}
ε_tail ≤ R_ub / (Z_enum + R_ub)
```

Incremental weight:

```
log w_t^{(k)} = log w_{t-1}^{(k)}
 + log p(a|T) + Σ log p(z|x_e) + Σ log φ_g
 + log p(c_t|c_{t-1}) + log p(Γ_t|Γ_{t-1})
 - log q(a,Γ|...)
```

Resample when `ESS < N/2`; systematic; once per batch. MH acceptance:
`α=min(1, π(p')q(p'→p)/(π(p)q(p→p')))`; two sweeps are a heuristic, not
convergence.

Continuous state:

```
x = [u,v,log w,log h, u_dot,v_dot,(log w)_dot,(log h)_dot]
F(Δt) = [[I4, g(Δt) I4],[0, d(Δt) I4]],  z = [u,v,log w,log h]
```

with `d(Δt)=exp(-λΔt)`, `g(Δt)=(1-d)/λ`, `λ=ln2/2.0`, and UKF parameters
`n=8, α=0.9, β=2, κ=0` (see ADR-012). The old `α=0.98` damping is removed.

Details: `05_PROBABILISTIC_INFERENCE/*`.

**Implementation note (2026-11-27, do not modify the equations above):** the
filter realization uses the posterior as the assignment proposal, so the
incremental weight collapses to `log w_t^{(k)} = log w_{t-1}^{(k)} + log Z_t` with
the `log p(Γ_t|Γ_{t-1})` term retained inside the target; the algebraic
equivalence with the generic `q(a,Γ|…)` form above is derived in
`14_VALIDATION/ARCHITECTURAL_INCONSISTENCY_REGISTER.md` (derivation D.2). The
docstring in `rhan_atlas/inference/weights.py` still describes the uniform
proposal and is stale (register AI-007).

## 10. Belief, lag, checkpoint

```
B_t = (b_t^filter, s_{t-L+1:t}, m_{t-L+1}, L^refs_{1:t}, C_t, U_t, status)
```

`m` is the normalized forward filtering posterior at the oldest lag epoch. It is
never multiplied into the posterior again. Smoothing uses only factors after the
target epoch. See `05_PROBABILISTIC_INFERENCE/BOUNDARY_CHECKPOINT.md`,
`FIXED_LAG_SMOOTHING.md`, `06_BELIEF_AND_WORLD_MODEL/BELIEF_STATE.md`.

## 11. World model and adaptation

Transition `p(S_{t+1}|S_t,a_t,C_t)`, observation
`p(O_t|S_t,V_t,Q_t,C_t)`. Predictions never enter the observation store.

Sensing creates a new observation; computation replaces a factor with a
`supersedes` link. Budgets: ≤3 computations/epoch, ≤2 requests/episode. VOI and
VOC are separate. See `06_BELIEF_AND_WORLD_MODEL/`, `07_ADAPTIVE_INTELLIGENCE/`.

## 12. Decision

```
d* = argmin_d E_{S~B}[L(d,S)]
```

subject to safety, coverage, eligibility. Abstain on high expected loss, high
conflict, incomplete inference, missing calibration, or unsupported capability.
Posterior probability ≠ calibration ≠ evidence sufficiency ≠ decision risk ≠
action eligibility. See `07_ADAPTIVE_INTELLIGENCE/DECISION_AND_ABSTENTION.md`.

## 13. Causal and memory

Only registered SCMs answer `do`/counterfactuals; unidentified queries return
bounds or `NOT_IDENTIFIED`. Memory has five classes; replay never re-counts
evidence; deleted records cannot re-enter as new witnesses.
See `08_CAUSAL_REASONING/`, `09_MEMORY/`.

## 14. Software

Python 3.10; NumPy/SciPy core; PyTorch confined to perception; JSON + npz +
SQLite; `jsonschema`; typed config; append-only audit. The inference core has no
Torch dependency and is testable on synthetic data. See
`11_SOFTWARE_ENGINEERING/PACKAGE_ARCHITECTURE.md` and `12_SCHEMAS/`.

## 15. Training

Stages 1–16; losses `L_det, L_assoc, L_scene, L_dependency, L_reliability,
L_factor, L_belief, L_world, L_sense, L_compute, L_causal`, plus calibration. No
independent complementarity loss. Gradient ownership is explicit; the filter is
not a learned recurrent updater. See `10_TRAINING/`.

## 16. Verification

Independent exact oracle, property tests (P-01…P-15), probabilistic tests
(V-01…V-10), integration (I-01…I-12), failure injection (F-01…F-14), and a
cumulative gate matrix G0–G9. No gate is passed by documentation. See
`14_VALIDATION/`.

**Live gate status (2026-11-27):** per `14_VALIDATION/ACCEPTANCE_MATRIX.md`
v1.5 and `VERIFICATION_LOG.md` v2.2 — G0–G2 `PASS`; G3 `PASS` (C1 protocol:
2000-trial NEES, normalised 0.9833, coverage 0.9475); G4 `FAIL` against the
proposed thresholds (measured, post-C1-C: `g4_flrbpf_kl_report_after_c1c.json`);
C1-C fixed-lag smoothing `PARTIAL`; G5–G9 `NOT RUN` (G5-v2 contract drafted
under ADR-016; ADR-016 partially approved). Known architectural
inconsistencies: `14_VALIDATION/ARCHITECTURAL_INCONSISTENCY_REGISTER.md`.

## 17. Roadmap

Wave 0 lock → 1 foundations → 2 inference → 3 perception → 4 evidence/belief →
5 vertical slice → 6 world → 7 adaptation → 8 memory → 9 multimodal → 10 causal →
11 unification. Critical path: 0→1→2→4→5. See
`15_IMPLEMENTATION_ROADMAP/MASTER_ROADMAP.md`.

## 18. Claims status

| Claim | Status |
|---|---|
| RHAN beats mean-feature aggregation | NOT SUPPORTED (Stage 1C) |
| Learned recurrent evidence core helps | NOT SUPPORTED (V2/V3) |
| Exact duplicate invariance | Mechanically verified under V3.1 preconditions |
| Certified near-duplicate handling | NOT TESTED in Stage 1C (ADR-015) |
| Forge 1 pp non-inferiority power result | REPORTED / UNVERIFIED (ADR-014) |
| Verified-untrusted neutrality | Mechanically verified under V3.1 preconditions |
| Provenance grouping helps | Conditional, development evidence |
| General dependence detection | NOT ESTABLISHED |
| Learned reliability | NOT ESTABLISHED |
| Complementarity recognition | NOT ESTABLISHED |
| Calibrated uncertainty | NOT ESTABLISHED |
| Causal validity | NOT ESTABLISHED |
| Target architecture performance | NOT TESTED |

## 19. Limitations

No metric 3D, no moving camera, no general multi-camera association, no arbitrary
cross-entity covariance, no validated near-duplicate identity, no operational
safety certification. See `19_LIMITATIONS_AND_DEFERRED_CAPABILITIES/`.

## 20. Detailed document map

| Area | Directory |
|---|---|
| Charter | `00_PROJECT_CHARTER/` |
| Audit | `01_REPOSITORY_AUDIT/` |
| Architecture | `02_SYSTEM_ARCHITECTURE/` |
| Perception | `03_PERCEPTION/` |
| Observation/evidence | `04_OBSERVATION_AND_EVIDENCE/` |
| Inference | `05_PROBABILISTIC_INFERENCE/` |
| Belief/world | `06_BELIEF_AND_WORLD_MODEL/` |
| Adaptive/decision | `07_ADAPTIVE_INTELLIGENCE/` |
| Causal | `08_CAUSAL_REASONING/` |
| Memory | `09_MEMORY/` |
| Training | `10_TRAINING/` |
| Software | `11_SOFTWARE_ENGINEERING/` |
| Schemas | `12_SCHEMAS/` |
| Audit/replay | `13_AUDIT_AND_REPRODUCIBILITY/` |
| Verification | `14_VALIDATION/` |
| Roadmap | `15_IMPLEMENTATION_ROADMAP/` |
| ADRs | `16_ARCHITECTURE_DECISIONS/` |
| Traceability | `17_RESEARCH_TRACEABILITY/` |
| Examples | `18_REFERENCE_EXAMPLES/` |
| Limitations | `19_LIMITATIONS_AND_DEFERRED_CAPABILITIES/` |

## 21. Direct document links

- [System identity](00_PROJECT_CHARTER/SYSTEM_IDENTITY.md)
- [Architectural authority](00_PROJECT_CHARTER/ARCHITECTURAL_AUTHORITY.md)
- [Claims hierarchy](00_PROJECT_CHARTER/CLAIMS_HIERARCHY.md)
- [Repository inventory](01_REPOSITORY_AUDIT/REPOSITORY_INVENTORY.md)
- [Research inventory](01_REPOSITORY_AUDIT/RESEARCH_INVENTORY.md)
- [System contract](02_SYSTEM_ARCHITECTURE/SYSTEM_CONTRACT.md)
- [Subsystem registry](02_SYSTEM_ARCHITECTURE/SUBSYSTEM_REGISTRY.md)
- [Canonical world state](02_SYSTEM_ARCHITECTURE/CANONICAL_WORLD_STATE.md)
- [Visual ontology](03_PERCEPTION/VISUAL_ONTOLOGY_V1.md)
- [Image-to-factor pipeline](03_PERCEPTION/IMAGE_TO_FACTOR_PIPELINE.md)
- [Observation schema](04_OBSERVATION_AND_EVIDENCE/OBSERVATION_SCHEMA.md)
- [Provenance and duplicates](04_OBSERVATION_AND_EVIDENCE/PROVENANCE_AND_DUPLICATES.md)
- [Evidence factor model](04_OBSERVATION_AND_EVIDENCE/EVIDENCE_FACTOR_MODEL.md)
- [Dependence model](04_OBSERVATION_AND_EVIDENCE/DEPENDENCE_MODEL.md)
- [Joint probability model](05_PROBABILISTIC_INFERENCE/JOINT_PROBABILITY_MODEL.md)
- [FL-RBPF specification](05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md)
- [Murty assignment](05_PROBABILISTIC_INFERENCE/MURTY_ASSIGNMENT.md)
- [Branch and bound](05_PROBABILISTIC_INFERENCE/BRANCH_AND_BOUND.md)
- [UKF and continuous state](05_PROBABILISTIC_INFERENCE/UKF_AND_CONTINUOUS_STATE.md)
- [Boundary checkpoint](05_PROBABILISTIC_INFERENCE/BOUNDARY_CHECKPOINT.md)
- [Belief state](06_BELIEF_AND_WORLD_MODEL/BELIEF_STATE.md)
- [Predictive world model](06_BELIEF_AND_WORLD_MODEL/PREDICTIVE_WORLD_MODEL.md)
- [Active perception](07_ADAPTIVE_INTELLIGENCE/ACTIVE_PERCEPTION.md)
- [Decision and abstention](07_ADAPTIVE_INTELLIGENCE/DECISION_AND_ABSTENTION.md)
- [Structural model registry](08_CAUSAL_REASONING/STRUCTURAL_MODEL_REGISTRY.md)
- [Training architecture](10_TRAINING/TRAINING_ARCHITECTURE.md)
- [Package architecture](11_SOFTWARE_ENGINEERING/PACKAGE_ARCHITECTURE.md)
- [Schemas](12_SCHEMAS/README.md)
- [Audit architecture](13_AUDIT_AND_REPRODUCIBILITY/AUDIT_ARCHITECTURE.md)
- [Verification strategy](14_VALIDATION/VERIFICATION_STRATEGY.md)
- [Acceptance matrix](14_VALIDATION/ACCEPTANCE_MATRIX.md)
- [Master roadmap](15_IMPLEMENTATION_ROADMAP/MASTER_ROADMAP.md)
- [ADR index](16_ARCHITECTURE_DECISIONS/ADR_INDEX.md)
- [Historical findings](17_RESEARCH_TRACEABILITY/HISTORICAL_FINDINGS.md)
- [Five-view example](18_REFERENCE_EXAMPLES/FIVE_VIEW_INFERENCE.md)
- [Known limitations](19_LIMITATIONS_AND_DEFERRED_CAPABILITIES/KNOWN_LIMITATIONS.md)
- [Consistency report](CONSISTENCY_REPORT.md)
- [Verification log](VERIFICATION_LOG.md)
