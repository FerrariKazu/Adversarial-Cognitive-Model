# 07 — Evidence Relationship Model (ERP)

## 1. Enforcement taxonomy (decision)

Every relation is assigned exactly one *epistemic mode* determining how it is established.

| Relation | Mode | Source | Status values |
|----------|------|--------|---------------|
| Exact identity | **Deterministic** | Content hash | `DETERMINISTIC_TRUE` / `NOT_IDENTICAL` |
| Known transformation (near-duplicate by construction) | **Deterministic from metadata** | `transform_history` verified | `VERIFIED_TRANSFORM` |
| Acquisition (same session, sensor, adjacency) | **Metadata, else learned** | OR fields; forensic estimator | `KNOWN`, `ESTIMATED(p)`, `UNKNOWN` |
| Shared physical source | **Metadata, else latent inference** | `source_id`, `sensor_id`; latent partition posterior | `KNOWN`, `POSTERIOR(p)`, `UNKNOWN` |
| Statistical dependence | **Probabilistic inference** (empirical-Bayes strength) | Shared-error model + historical error correlation | `POSTERIOR(ρ, CI)` |
| Information overlap | **Learned estimator** (operational) | Conditional-information head | `ESTIMATED(ω, CI)` |
| Complementarity | **Learned estimator** (operational) | Conditional-information head over sets | `ESTIMATED(ς, CI)` |
| Visual similarity | **Diagnostic only** | Embedding cosine | `DIAGNOSTIC` (never an input to likelihood) |
| Verified-untrusted | **Deterministic gate, conditional** | Verified verdict + precondition certificate | `GATED` / `NOT_CERTIFIED` |

Relations the data cannot resolve remain `UNRESOLVED`; they are **sampled** (marginalised), never replaced by a point guess.

## 2. Relation status lifecycle

```mermaid
stateDiagram-v2
  [*] --> UNKNOWN
  UNKNOWN --> ESTIMATED: learned head proposes
  UNKNOWN --> KNOWN: metadata supplied
  ESTIMATED --> CORROBORATED: independent estimators or later evidence agree
  ESTIMATED --> REFUTED: contradicted by verified metadata or later evidence
  KNOWN --> VERIFIED: independent verification
  KNOWN --> REFUTED: metadata found inconsistent
  CORROBORATED --> VERIFIED: independent verification
  VERIFIED --> VERIFIED
  REFUTED --> UNKNOWN: reset with new hypothesis
  note right of VERIFIED
    Only VERIFIED and DETERMINISTIC
    relations enter hard constraints
  end note
```

## 3. Latent source-cluster model

**Latent variable.** Each canonical item $i$ has a latent source-cluster label $c_i$; the partition $\mathcal C=\{c_i\}$ defines groups whose errors may be dependent.

**Prior.** Chinese-restaurant-process with concentration $\alpha$, modified by hard constraints:
$$
p(\mathcal C)\propto \mathrm{CRP}(\mathcal C;\alpha)\cdot\prod_{(i,j)\in\mathrm{ML}}1[c_i=c_j]\cdot\prod_{(i,j)\in\mathrm{CL}}1[c_i\ne c_j].
$$
Must-link (ML) pairs: verified transformations, verified same sensor/session. Cannot-link (CL): verified different physical sources. $\alpha$ depends on provenance completeness: $\alpha_{\mathrm{known}}$ larger (many independent sources plausible) vs. $\alpha_{\mathrm{unk}}$ small for unknown-source pools (conservative: few clusters → more dependence discount).

**Likelihood of pairwise forensic evidence.** For non-constrained pairs, a **pair head** $\phi_\theta(\mathbf x_{ij})\in\mathbb R$ gives a log-odds of same-cluster membership from *acquisition-valid features* $\mathbf x_{ij}$:

* metadata agreement (session, sensor, time gap, clock uncertainty),
* camera pose differences (baseline, rotation),
* **forensic low-level features:** sensor-noise-residual correlation, compression fingerprint agreement, resampling traces, pixel-level registration residual after alignment (detects crops/rescales of the same capture),
* *no semantic embedding similarity.*

Semantic similarity is excluded because two photographs of the *same object* by *different independent sources* are semantically similar but should **not** be clustered (they provide independent evidence about the object); and one source can produce semantically different images with shared errors. Embedding similarity is retained only as a **diagnostic** and in a pre-specified ablation (to quantify the harm of using it).

**Posterior.** $p(\mathcal C\mid\mathbf x,\mathrm{meta})\propto p(\mathcal C)\exp\big(\sum_{i<j}[c_i=c_j]\,\phi_\theta(\mathbf x_{ij})\big)$, a correlation-clustering model. Samples $\mathcal C^{(s)}$ are drawn by Gibbs sweeps (initialised from thresholded $\sigma(\phi)$ connected components; 20 sweeps; $S$ per compute tier). Items count $\le64$ so this is cheap on CPU.

## 4. Dependence strength

For cluster $c$ of acquisition type $\vartheta_c$ (e.g., same-session-same-sensor, crop-of-same-capture, same-platform-different-sensor), the equicorrelation parameter $\rho_c$ has an **empirical-Bayes posterior**:

$$
\rho_c\sim\mathrm{Beta}\big(a_{\vartheta_c}+\mathrm{pos},\;b_{\vartheta_c}+\mathrm{neg}\big)
$$

where $a_\vartheta,b_\vartheta$ come from the **provenance memory**, which accumulates, per acquisition type, the *observed correlation of residual evidence errors* across items on **labelled episodes** (for item pairs of that type, correlation between $\mathbf 1[\text{error}_i]-\bar e$ and $\mathbf 1[\text{error}_j]-\bar e$, or the correlation of log-evidence residuals against teacher posteriors). This gives dependence a **real-data grounding without requiring synthetic generator labels**: the estimate is *learned from how sources actually fail together*. For types with insufficient data, the prior is broad and biased toward high $\rho$ (conservative).

A learned **strength head** $\rho_\theta$ may refine within a type using pair features, but is regularised toward the empirical-Bayes type prior and only deployed if it improves held-out posterior quality.

## 5. Information overlap and complementarity estimation

Operational definitions (file 05 §4). A **conditional-information head** $\hat\Gamma_\theta(S,j)$ takes a set $S$ (size $\le 4$ for tractability) of evidence items plus a candidate $j$, via a set-transformer with 2 layers, and predicts

$$
\hat\Gamma_\theta(S,j)\approx \mathbb E_{y\sim p(\cdot\mid S)}\Big[\mathrm{KL}\big(p(\cdot\mid S\cup j)\,\|\,p(\cdot\mid S)\big)\Big]\;=\;I(y;o_j\mid o_S)\text{ (expected information gain)}.
$$

Then $\omega_{ij}=1-\hat\Gamma(\{i\},j)/\hat\Gamma(\emptyset,j)$ and synergy $\varsigma_{ij}=\hat\Gamma(\{i\},j)-\hat\Gamma(\emptyset,j)$ (positive ⇒ complementary). For groups, hyperedge synergy is $\varsigma_S=\hat\Gamma(S\setminus j,j)-\hat\Gamma(\emptyset,j)$ for the group-defining item ordering; to avoid order arbitrariness, the group synergy is the *average over leave-one-out orderings*.

**Training targets (provenance):** teacher posteriors from (i) the **exact reference inference** on synthetic data, and (ii) on real data, a **privileged teacher**: a model with access to all views and to metadata, calibrated by cross-validation, whose posterior with and without item $j$ gives $\Gamma^{\mathrm{teach}}$. Teacher noise is handled by Gaussian-noise regression with target variance from teacher ensembles (K=5). **No claim of "true" overlap on real data is made** — the quantity is *model-relative*, flagged `TEACHER_RELATIVE`.

## 6. Higher-order interactions

Pairwise relations are insufficient in two cases, both supported:

1. **Group dependence:** a cluster is a hyperedge with a single common-cause latent $\epsilon_c$; shared-error structure is *not* a sum of pairwise terms (three items from one faulty source are not three independent pair problems). Handled by the cluster formulation ($n_{\mathrm{eff}}$) rather than pairwise discounting.
2. **Group complementarity / synergy:** e.g., three viewpoints that jointly resolve a symmetric ambiguity. Handled by hyperedges with $\varsigma_S$ and the set-level $\chi_\theta$ term, with $|S|\le4$ at T1 and $\le 8$ at T2.

## 7. Verified-untrusted gate: certified preconditions

The gate acts only when a **Gate Certificate** exists:

| Precondition | Verification |
|--------------|--------------|
| P1: trust verdict is `VERIFIED` (not self-reported) | OR `known_reliability.verification=VERIFIED` |
| P2: untrusted-regime output independent of $y$ | Experimenter/source-class declaration recorded as `INDEPENDENCE_DECLARED`; for learned source classes, a **statistical test** on labelled data (mutual information between source output and truth not distinguishable from zero at a pre-specified level, with power analysis) |
| P3: verdict applies to this observation (scope match: source, time, modality) | Metadata scope check |
| P4: gate not applied in direction of adversarial reversal | Class not flagged `ADVERSARIAL` |

If any fails, no gate; soft discount only. Certificate id is recorded in the trace.

## 8. Relation computation tiers

| Tier | Relation computation |
|------|----------------------|
| T0 | Deterministic relations and metadata only |
| T1 | + pair head, $S=16$ partition samples, strength from type prior |
| T2 | + pair features at high resolution (forensic residuals), conditional-information head up to $\lvert S\rvert=8$, $S=64$ samples, strength head |
| T3 | + counterfactual relation queries ("if items i,j were the same source...") for sensitivity analysis |

## 9. Sensitivity to relation uncertainty

ERP reports the **relation-sensitivity** of the final decision: the fraction of relation samples for which the decision (arg-max or action) changes, $\varphi=\Pr_s[d^{(s)}\ne \bar d]$. If $\varphi>\varphi_{\max}$ (default 0.1) the DAG treats this as a source of *insufficiency* and VCC may request provenance clarification as an acquisition action ("ask for source/session metadata").

## 10. Relation graph data structure

```mermaid
erDiagram
  EVIDENCE_ITEM ||--o{ RELATION : participates
  RELATION {
    string relation_id
    string type
    string mode
    string status
    float probability
    float ci_low
    float ci_high
    string provenance_confidence
    string estimator_version
  }
  RELATION ||--o{ HYPEREDGE_MEMBER : has
  HYPEREDGE_MEMBER }o--|| EVIDENCE_ITEM : member
  SOURCE_CLUSTER ||--o{ EVIDENCE_ITEM : groups
  SOURCE_CLUSTER {
    string cluster_id
    float rho_mean
    float rho_ci_low
    float rho_ci_high
    string acquisition_type
  }
  GATE_CERTIFICATE }o--|| EVIDENCE_ITEM : applies_to
```

## 11. Interfaces

* **In:** `OR[]`, `ETI[]`, `AssociationResult`, `ProvenanceMemory`.
* **Out:** `RelationGraph{items, relations[], hyperedges[], partition_samples[S], rho_posteriors, gate_certificates, sensitivity}`.
* Schema: file 20.

## 12. Limitations

* Forensic features (sensor noise, compression) are strong for photographs from cameras but weak for rendered/synthetic images and unavailable for some modalities; there, relations fall back to metadata or `UNKNOWN` with conservative priors.
* CO3D provides capture sessions per sequence but not necessarily independent-source labels; real-data dependence is thus grounded in empirical error correlation, which requires labelled episodes in sufficient volume (`REQUIRES_AUTHORISATION` for any new data collection).
* Complementarity targets are teacher-relative; they are not ground truth.
