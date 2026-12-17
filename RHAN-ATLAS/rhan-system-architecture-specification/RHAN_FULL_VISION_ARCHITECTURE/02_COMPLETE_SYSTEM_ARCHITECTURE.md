# 02 — Complete System Architecture

## 1. Notation (global; used throughout the dossier)

| Symbol | Meaning |
|--------|---------|
| $o_i$ | Raw observation $i$; $\mathrm{OR}_i$ its Observation Record |
| $m_i\in\mathcal M$ | Modality of $o_i$ |
| $\tau_i$ | Timestamp (with uncertainty $\sigma_{\tau,i}$) |
| $\mathbf T_i=\{\mathbf t_{i,j}\}_{j=1}^{N_i}$ | Token set from ENC, each $\mathbf t\in\mathbb R^{d}$, $d=384$ |
| $k\in\{1..K_t\}$ | Entity index (persistent), $K_t$ varies with time |
| $a_{i}\in\Delta^{K_t+1}$ | Association posterior of observation $i$ over entities plus "new" |
| $\pi\in\Pi$ | A proposition (e.g., "entity $k$ has category $c$") |
| $\mathcal Y_\pi$ | Value space of proposition $\pi$ |
| $e_i^{\pi}$ | Evidence item from $o_i$ about $\pi$ |
| $\boldsymbol\ell_i^\pi\in\mathbb R^{\lvert\mathcal Y_\pi\rvert}$ | Log-evidence vector of $e_i^\pi$ |
| $\mathcal R$ | Relation graph; $R^{(r)}_{ij}$ relation of type $r$ |
| $\mathcal C$ | Source-cluster partition of evidence items |
| $B_t$ | Belief state at time $t$ |
| $\mathbf s_t^k=(\mathbf h_t^k,\mathbf z_t^k)$ | Per-entity world-model state (deterministic, stochastic) |
| $u(d,y)$ | Utility of decision $d$ when truth is $y$ |

Dimensions: token dim $d=384$; entity slot dim $d_s=256$; stochastic entity latent $|\mathbf z|=64$; relation embedding dim $d_r=64$. Initial backbone: ViT-S/14 or B/14 class self-supervised model (frozen), $N_i\approx 256$ patch tokens + 1 global token per RGB view at 224–448 px.

## 2. The three-layer organisation

RHAN is organised in three layers; each layer has a distinct *epistemic character*.

```mermaid
flowchart TB
  subgraph L1["Layer 1: Signal to Evidence (learned perception, deterministic bookkeeping)"]
    ENC["ENC"]
    OBM["OBM"]
  end
  subgraph L2["Layer 2: Evidence Intelligence (probabilistic inference over a ledger)"]
    EAE["EAE"]
    ERP["ERP"]
    ELA["ELA"]
  end
  subgraph L3["Layer 3: State, Prediction and Decision (belief, world model, policy)"]
    BSM["BSM"]
    PWM["PWM"]
    VCC["VCC"]
    DAG["DAG"]
  end
  MAS[("MAS: memory and audit")]
  L1 --> L2 --> L3
  L3 -- "requests, compute tiers" --> L1
  L1 -.-> MAS
  L2 -.-> MAS
  L3 -.-> MAS
```

* **Layer 1** may be heavily neural but its *outputs are typed* (tokens with uncertainty; records with tri-state provenance).
* **Layer 2** is where structural guarantees live (canonicalisation, gating, set-invariance) and where relation posteriors are estimated.
* **Layer 3** holds the evolving world representation and the decision-theoretic policy.

## 3. The four shared data structures

### 3.1 Observation Record (OR)
Immutable. Created once by OBM. Contents specified in file 05. Key property: every field is `Known(value, verification)` or `Unknown`.

### 3.2 Evidence Item (EI)
$$
e_i^{\pi} = \big(\pi,\; \mathrm{ref}(\mathrm{OR}_i),\; \text{source}_i,\; \boldsymbol\ell_i^{\pi,+},\; \boldsymbol\ell_i^{\pi,-},\; \rho_i,\; \Sigma_i,\; \text{version}\big)
$$
with $\boldsymbol\ell^{+},\boldsymbol\ell^{-}\ge 0$ the **separately stored** supporting and opposing log-evidence (net $\boldsymbol\ell=\boldsymbol\ell^+-\boldsymbol\ell^-$), $\rho_i$ the reliability triple (quality, informativeness, trust), and $\Sigma_i$ the uncertainty of the evidence estimate itself.

### 3.3 Relation Graph (RG)
A probabilistic hypergraph $\mathcal R=(V,E_2,E_{\ge3})$ over evidence items with typed, tri-state edges (file 07). Higher-order hyperedges $E_{\ge 3}$ capture group-level dependence (a shared source cluster) and group-level complementarity (items informative only jointly).

### 3.4 Belief State (B)
$$
B_t=\Big(\{\mathcal H^k_t\}_{k},\; \mathcal G_t,\; \Pi_t,\; \mathcal K_t,\; \mathcal Q_t,\; \mathcal U_t,\; \mathrm{refs}\Big)
$$
entity hypothesis posteriors $\mathcal H^k$, scene-relation beliefs $\mathcal G$, proposition table $\Pi$, conflict records $\mathcal K$, unresolved questions $\mathcal Q$, uncertainty decomposition $\mathcal U$, and refs to ledger entries (file 08).

## 4. Information flow for one observation

```mermaid
sequenceDiagram
  participant S as Source
  participant V as Validator
  participant ENC
  participant OBM
  participant EAE
  participant ERP
  participant ELA
  participant PWM
  participant BSM
  participant VCC
  participant DAG
  participant MAS
  S->>V: raw observation + metadata
  V->>OBM: validated payload
  OBM->>OBM: hash, canonicalise, duplicate check
  OBM->>MAS: write OR (append-only)
  OBM->>ENC: payload for encoding (skip if exact duplicate)
  ENC->>EAE: tokens + uncertainty
  EAE->>EAE: object proposals, association posterior
  EAE->>ERP: association + entity context
  OBM->>ERP: metadata relations
  ERP->>ELA: relation graph delta
  ELA->>ELA: evidence items, reliability, cluster-aware aggregation
  PWM->>BSM: predicted prior and surprise reference
  ELA->>BSM: evidence posterior + accounting
  BSM->>BSM: revise, detect conflict, update questions
  BSM->>PWM: filtered state for next prediction
  BSM->>VCC: belief, uncertainty, decision stakes
  BSM->>DAG: belief + sufficiency inputs
  VCC->>S: acquisition request (optional)
  DAG->>S: ANSWER / ACT / REQUEST / ABSTAIN / ESCALATE
  BSM->>MAS: trace of revision
```

## 5. How the subsystems interact mathematically (the core loop)

For each epoch $t$ (an epoch is a batch of observations that share a decision time):

1. **Canonical set.** $\mathcal O_t^{\mathrm{can}}=\mathrm{Canon}(\mathcal O_{1:t})$ — exact duplicates merged (multiplicity recorded, not used by inference).
2. **Association.** For each $o_i$ and its detected objects $j$: $a_{ij}=p(\text{entity}=k\mid \mathbf T_{ij},\mathcal W_{t|t-1},\mathrm{geom}_i)$.
3. **Relations.** $\mathcal R_t \sim p(\mathcal R\mid \mathcal O^{\mathrm{can}}_t,\mathrm{meta},\mathbf T)$ — sampled $S$ times (S=16 default; 64 at tier T2).
4. **Evidence.** Each EI produced by an evidence head $g_\theta$ conditional on its own tokens and entity context: $\boldsymbol\ell_i^\pi=g_\theta(\mathbf T_i,\mathbf s^{k}_{t|t-1},\pi)$. Note $g_\theta$ may *not* see other evidence items — cross-item coupling enters only through $\mathcal R$ (file 06 §3).
5. **Aggregation.** For each sample $\mathcal R^{(s)}$ with cluster partition $\mathcal C^{(s)}$:
$$
\log p_\theta^{(s)}(y\mid \mathcal E)=\log p_{\mathrm{prior}}(y)+\sum_{c\in\mathcal C^{(s)}}\psi_\theta\big(\{\boldsymbol\ell_i\}_{i\in c},\,\rho_c\big)_y-\log Z
$$
and the **relation-marginalised posterior** is $\bar p(y)=\tfrac1S\sum_s p^{(s)}(y\mid\mathcal E)$. The prior $p_{\mathrm{prior}}$ comes from PWM (prediction) combined with semantic memory.
6. **Belief revision.** $B_t=U_\theta(B_{t-1},\bar p,\mathcal R_t,\mathcal K^{\mathrm{new}})$ — file 08.
7. **Prediction.** $\mathcal W_{t+1|t}=\mathrm{Trans}(\mathcal W_{t|t},a_t)$ — file 11.
8. **Decision/VOI.** Gate and controller (files 12, 13, 16).

## 6. Order-invariant vs. order-sensitive inference

* **Evidence integration** at a fixed world state is a *set function*: permuting the canonical evidence set leaves $\bar p$ unchanged (verified structurally).
* **Temporal filtering** across epochs is *order-sensitive* **only through the world-model transition**. For entities whose transition is identity (static), $B_t$ depends only on the union of evidence — "equivalent complete evidence sets produce consistent final beliefs" is **guaranteed** for static entities and **tested, not guaranteed,** for dynamic ones.
* Each entity carries a flag `order_semantics ∈ {EXCHANGEABLE, ORDERED}` set by PWM's dynamics classifier and recorded in trace.

## 7. Structural guarantees vs. learned capabilities (system-wide)

```mermaid
flowchart LR
  subgraph STRUCT["Structural (enforced by construction)"]
    S1["Exact-duplicate canonicalisation"]
    S2["Verified-untrusted gate with precondition check"]
    S3["Set-invariant aggregation"]
    S4["Tri-state provenance"]
    S5["Append-only trace"]
    S6["Ledger-derived beliefs and retraction"]
  end
  subgraph PROB["Probabilistic inference (rules, not losses)"]
    P1["Relation marginalisation"]
    P2["Cluster-aware evidence combination"]
    P3["Bayesian filter predict and update"]
    P4["Entity assignment with new-entity option"]
  end
  subgraph LEARN["Learned (supervised or self-supervised)"]
    L1["Encoders and adapters"]
    L2["Evidence heads"]
    L3["Relation heads"]
    L4["Reliability heads"]
    L5["World-model dynamics"]
    L6["VOI and compute policies"]
  end
  STRUCT --> PROB --> LEARN
```

## 8. Component responsibility matrix

| Component | Owns | Does **not** do |
|-----------|------|-----------------|
| ENC | Token extraction, per-token uncertainty | Reliability judgement, relation inference |
| OBM | Identity, hash, tri-state metadata | Any learned inference |
| EAE | Entities, association posterior, birth/death | Category evidence (that is ELA) |
| ERP | Relations of 7 types with uncertainty | Aggregating evidence |
| ELA | Evidence items, reliability, aggregation, accounting | Temporal dynamics |
| BSM | State, revision, conflicts, questions | Raw perception |
| PWM | Transition, prediction, surprise | Deciding what to observe |
| VCC | VOI, acquisition, compute tier | Producing beliefs |
| DAG | Decision under risk, abstention | Modifying beliefs |
| MAS | Storage, audit, retrieval, expiry | Inference |

## 9. Compute graph by tier

| Tier | Name | Active components | Typical use |
|------|------|-------------------|-------------|
| T0 | Ledger-only | OBM, ERP(det), ELA on cached tokens, BSM, DAG | Duplicate arrivals, cheap updates |
| T1 | Standard | + ENC, EAE, ERP learned, S=16 | Default |
| T2 | Deep-inspection | + high-res crops, S=64 relation samples, higher-order relations, deeper association | Ambiguity or conflict |
| T3 | Predictive-deep | + PWM rollouts M=32, counterfactuals | High-stakes, dynamic scenes |

## 10. Scaling envelope

Evidence items per entity per epoch: designed for $\le 64$ canonical items (relation graph $O(n^2)$ with sparsification beyond 64). Entities per scene: $\le 32$ at T1 with sparse interaction graph (k-NN on 3D position, $k=6$) beyond 8. Streams: up to 30 fps ingestion with *keyframe-gated* encoding (adaptive compute, file 13).
