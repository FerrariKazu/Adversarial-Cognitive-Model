# 00 — Executive Architecture Overview

**Document status:** Architecturally specified (claim level C0 unless stated otherwise — see §27 of this dossier, file 27 and file 24).
**Audience:** Implementation team (DeepSeek), research governance, reviewers.
**Version:** RHAN-Core 1.0 architecture baseline.

---

## 1. One-paragraph definition

**RHAN (Recurrent Hybrid Attention Network) is a perception system whose central object is not a feature vector or a class probability, but an auditable, object-centric *belief state* that is maintained over an explicit *evidence ledger* and an explicit *world model*.** Every incoming observation becomes a typed, provenance-carrying record. Records are turned into evidence items that inform named propositions about entities. Relations between evidence items (identity, acquisition, shared source, dependence, overlap, complementarity) are first-class latent or observed variables. Beliefs are *recomputable functions of the ledger*, so they can be explained, retracted, and revised. A predictive world model proposes what should happen next, and the discrepancy between prediction and observation drives belief revision, active acquisition of further evidence, and adaptive allocation of computation. Decisions are made by a risk-parameterised policy that treats *decision confidence* and *evidence sufficiency* as different quantities.

**Identity statement:** *Reliable Adaptive Visual Perception.* RHAN tries to determine **what its evidence actually supports**, not merely to output the most likely label.

## 2. The selected architecture: "Ledger-Grounded Entity Belief Machine" (LGEBM)

There is exactly one committed architecture. Its name in this dossier is **RHAN-Core**. It has **nine runtime subsystems** and **one persistent substrate**:

| # | Subsystem | Code | Single computational purpose |
|---|-----------|------|------------------------------|
| 1 | Modality Encoders & Adapters | **ENC** | Turn raw signals into typed token sets in a shared interface (ETI) with per-token uncertainty |
| 2 | Observation Manager | **OBM** | Create canonical Observation Records; enforce exact identity; keep unknown fields unknown |
| 3 | Entity Association Engine | **EAE** | Maintain persistent entity hypotheses; infer which observed object is which entity (or a new one) |
| 4 | Evidence Relationship Processor | **ERP** | Establish and quantify the seven relation types between evidence items |
| 5 | Evidence Ledger & Aggregator | **ELA** | Convert evidence items into supporting / opposing log-evidence under the relation structure; produce the order-invariant evidence posterior |
| 6 | Belief-State Manager | **BSM** | Hold structured beliefs; run predict–update revision; manage conflicts and unresolved questions |
| 7 | Predictive World Model | **PWM** | Entity-centric latent dynamics; predict changes to the scene representation; supply priors and surprise |
| 8 | Value-of-Information & Compute Controller | **VCC** | Choose acquisition actions and compute tiers by expected net utility |
| 9 | Decision & Action Gate | **DAG** | Turn beliefs into ANSWER / ACT / REQUEST / ABSTAIN / ESCALATE under risk profiles |
| S | Memory & Audit Substrate | **MAS** | Five memories + an append-only computation trace that every explanation must cite |

The nine subsystems are **not parallel modules glued by attention**. They are connected through exactly four shared data structures:

1. **Observation Record (OR)** — immutable.
2. **Evidence Item (EI)** — immutable once emitted, versioned if re-estimated.
3. **Relation Graph (RG)** — a probabilistic hypergraph over EIs, with tri-state edges.
4. **Belief State (B)** — a *derived, recomputable* structure over entities, propositions, relations and conflicts.

## 3. System-level diagram

```mermaid
flowchart LR
  subgraph IN["Inputs"]
    I1["RGB / video / multi-view"]
    I2["Depth / spatial"]
    I3["Audio / text / other"]
    I4["Metadata and provenance"]
  end
  ENC["ENC: encoders and adapters"]
  OBM["OBM: observation records"]
  EAE["EAE: entity association"]
  ERP["ERP: evidence relations"]
  ELA["ELA: evidence ledger and aggregation"]
  BSM["BSM: belief state and revision"]
  PWM["PWM: predictive world model"]
  VCC["VCC: value of information and compute"]
  DAG["DAG: decision and action gate"]
  MAS[("MAS: memories and audit trace")]
  I1 --> ENC
  I2 --> ENC
  I3 --> ENC
  I4 --> OBM
  ENC --> OBM
  OBM --> EAE
  OBM --> ERP
  EAE --> ELA
  ERP --> ELA
  ELA --> BSM
  PWM -- "prior and surprise" --> BSM
  BSM -- "posterior state" --> PWM
  BSM --> VCC
  BSM --> DAG
  VCC -- "acquisition request" --> IN
  VCC -- "compute tier" --> ENC
  VCC -- "compute tier" --> ERP
  VCC -- "compute tier" --> PWM
  DAG --> OUT["ANSWER / ACT / REQUEST / ABSTAIN / ESCALATE"]
  OBM -.-> MAS
  ELA -.-> MAS
  BSM -.-> MAS
  PWM -.-> MAS
  VCC -.-> MAS
  DAG -.-> MAS
  MAS -.-> BSM
  MAS -.-> EAE
```

## 4. The ten central architectural decisions (summary)

Full list with rationale: file 27. These are the decisions that distinguish RHAN from a classifier with extra heads.

1. **Beliefs are derived from a ledger, not stored as the primary truth.** Retraction of an observation or of a source's trust automatically changes beliefs via recomputation (truth maintenance). This is the structural basis of auditability and of safe continual learning.
2. **Seven distinct relation types, with different epistemic status.** Exact identity is deterministic. Acquisition relations come from metadata when present. Shared-source and dependence are latent variables with posteriors. Visual similarity is diagnostic only. Overlap and complementarity are *defined operationally* via conditional information, not by embedding similarity.
3. **Dependence is handled by a source-cluster latent partition**, not by pairwise attention. Evidence within a cluster is combined through a *shared-error* model and counted as fewer effective independent observations.
4. **Reliability is decomposed into three semantically-defined quantities** (quality, informativeness, trust) with different supervision sources. Confidence is never used as a reliability proxy.
5. **Verified-untrusted gating is applied only when its precondition holds** (the likelihood of the report under the untrusted regime is independent of the hypothesis). Otherwise a soft, learned discount is used and flagged as learned.
6. **Evidence is supervised at the belief-state level** (extending Grounded Evidence Learning V3), but **structural guarantees are never delegated to losses** (lesson V3, V3.1).
7. **Order-invariant evidence posterior + order-sensitive predict–update filter.** For static entities the posterior depends only on the evidence *set*. For dynamic entities, the world-model transition makes order matter, and this is explicit and recorded.
8. **The world model predicts changes to the entity-centric scene state in latent slot space**, never pixels, and every state cell carries an *epistemic status tag* (OBSERVED, INFERRED, PREDICTED, HYPOTHETICAL).
9. **Active perception and adaptive compute are one decision-theoretic problem** (net expected utility of acquisition or computation), implemented as an amortised policy distilled from Monte-Carlo VOI, with an explicit cost model.
10. **Simplicity is the default.** DeepSets-style aggregation is retained as a mandatory baseline and as a fallback path; recurrent and graph components are admitted only if they pass a *beat-the-baseline gate* on the preregistered validation suite (lesson Stage 1C, Evidence-system V1/V2, K=2 mixture).

## 5. What is guaranteed vs. what is learned

| Property | Mechanism | Class |
|----------|-----------|-------|
| Exact-duplicate invariance | Content-hash canonicalisation before any neural computation | **Structural guarantee** |
| Verified-untrusted insertion/removal invariance | Gate with precondition check in ERP; precondition recorded | **Structural guarantee (conditional)** |
| Permutation invariance of the evidence posterior (static case) | Set-function aggregation over canonical clusters | **Structural guarantee** |
| Unknown provenance remains unknown | Tri-state fields in OR | **Structural guarantee** |
| Explanations cite real computations | Audit trace is the only source for explanation generators | **Structural guarantee** |
| Shared-source dependence estimation | Latent partition posterior from ERP | **Learned + probabilistic inference** |
| Reliability estimation | Heads trained against defined targets | **Learned** |
| Complementarity use | Conditional-information head + aggregator | **Learned** |
| Calibration | Post-hoc calibration + conformal wrapper | **Learned/statistical, validated per distribution** |
| Prediction of dynamics | World model | **Learned** |
| Counterfactual answers | World model + abduction; identifiability-tagged | **Learned, conditional on causal assumptions** |

## 6. Realistic initial configuration (Milestone A–C)

* RGB only; CO3D-derived multi-view sequences; frozen self-supervised ViT backbone with trainable adapters; synthetic evidence generator for relation/belief supervision; entity count ≤ 8 per sequence; static-scene transition (identity) for the world model; no active acquisition beyond *retrieval* from a fixed frame pool.
* Runs on **one 24 GB GPU** for training of adapters and heads; **CPU-feasible** for the ledger/relation/belief subsystems after encoding.

## 7. Where the dossier goes next

* File 01 sets the system contract (what RHAN promises and refuses).
* Files 02–16 specify each subsystem with mathematics and interfaces.
* Files 17–18 specify training and the objective system.
* Files 19–21 specify runtime, schemas and audit.
* Files 22–23 give the engineering roadmap (Milestones A–G) and deployment.
* Files 24–27 give validation, traceability, limitations and decisions.

## 8. Honesty statement

At the time of writing, **no capability described in this dossier is claimed as experimentally demonstrated on real visual data.** The only established results inherited from the research history are: (a) exact-duplicate and verified-untrusted invariance by construction on the synthetic evidence tasks; (b) belief-state supervision improving reference-posterior prediction in synthetic settings; (c) provenance grouping helping in the synthetic generator; and (d) the Stage 1C **negative** result (RHAN 89.33% vs mean-feature LR 91.00%, −1.67 pp, 95% CI [−4.33, +0.67]) which is retained unchanged. The Stage 1D M2 reference-confusing condition remains *conditional* pending preregistration amendment and is not treated as confirmatory evidence.
