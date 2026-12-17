# 08 — Belief State and Revision (BSM)

## 1. The belief state

$$
B_t=\Big(\underbrace{\{\mathcal H_t^k\}_{k=1}^{K_t}}_{\text{entity hypotheses}},\;\underbrace{\mathcal G_t}_{\text{scene relations}},\;\underbrace{\Pi_t}_{\text{proposition table}},\;\underbrace{\mathcal K_t}_{\text{conflicts}},\;\underbrace{\mathcal Q_t}_{\text{unresolved questions}},\;\underbrace{\mathcal U_t}_{\text{uncertainty decomposition}},\;\underbrace{\mathcal A_t}_{\text{assumptions}},\;\underbrace{\mathrm{refs}_t}_{\text{ledger pointers}}\Big)
$$

### 1.1 Entity hypothesis $\mathcal H^k$

| Component | Mathematical structure | Nature |
|-----------|-----------------------|--------|
| Existence $\varrho^k$ | Beta posterior | Probabilistic |
| Category | Hierarchical **Dirichlet** $\mathrm{Dir}(\boldsymbol\alpha^k)$ over taxonomy with an explicit **OPEN** (unknown-class) component | Probabilistic + neural-parameterised |
| Attributes | Independent per-attribute Dirichlet / Gaussian-mixture posteriors | Probabilistic |
| Geometry | Gaussian on $\mathbb R^3$, matrix-Fisher on $SO(3)$, log-Gaussian extent | Probabilistic |
| Identity | Weighted set of association hypotheses (merge/split alternatives) | Symbolic-probabilistic |
| Dynamics latent | $\mathbf s^k=(\mathbf h^k,\mathbf z^k)$ | Neural |
| Branches | Up to $M_b=4$ **branches** with weights $w_b$, each a full alternative hypothesis (conflict preservation) | Mixture |

The **Dirichlet strength** $\alpha_0^k=\sum_c\alpha^k_c$ encodes epistemic uncertainty directly: $\alpha_0$ is *derived from effective independent evidence* (below) and can *drop* under conflict, so confidence is non-monotone.

### 1.2 Proposition table $\Pi$

Each entry: `{prop_id, entity, predicate, value_distribution, status ∈ {OBSERVED, INFERRED, PREDICTED, HYPOTHETICAL}, support_set, oppose_set, margin, n_eff, conflict_mass, last_changed_by, version}`. Propositions are *the unit of belief revision, question answering, and audit*.

### 1.3 Scene relations $\mathcal G$
Edge beliefs $\beta^r_{kl}$ with evidence pointers; revised like any proposition.

### 1.4 Conflicts $\mathcal K$ and questions $\mathcal Q$
Conflict records (file 10); questions: `{question_id, proposition, reason ∈ {LOW_EVIDENCE, CONFLICT, IDENTITY_UNRESOLVED, RELATION_UNRESOLVED, PROVENANCE_UNKNOWN, PREDICTION_SURPRISE}, decision_relevance, created_at}`. $\mathcal Q$ is the interface to active perception: a question persists until resolved or abandoned (cost-justified).

### 1.5 Uncertainty decomposition $\mathcal U$ (file 09)
Per proposition: aleatoric, epistemic, state (entity/identity), relation (provenance), and predictive components.

## 2. Substance: which parts are neural, probabilistic, symbolic

```mermaid
flowchart LR
  subgraph NEURAL["Neural"]
    N1["Evidence heads, reliability heads"]
    N2["Dynamics latent s"]
    N3["Pair, strength, information heads"]
    N4["Revision gates (calibration of update)"]
  end
  subgraph PROBA["Probabilistic (exact or sampled inference)"]
    P1["Dirichlet / Beta / Gaussian posteriors"]
    P2["Partition samples and marginalisation"]
    P3["Filter predict-update"]
    P4["Branch mixture weights"]
  end
  subgraph SYMB["Symbolic"]
    S1["Propositions, statuses, ledger refs"]
    S2["Conflict records, questions, assumptions"]
    S3["Identity hypotheses merge and split"]
  end
  NEURAL --> PROBA --> SYMB
  SYMB -. "constrains" .-> PROBA
  SYMB -. "queries" .-> NEURAL
```

The state *actively participates in inference*: (i) $\mathbf s^k_{t|t-1}$ conditions the evidence heads and the association; (ii) the proposition table sets which evidence heads are queried; (iii) open questions set VOI targets; (iv) conflict records modulate process noise and compute tier; (v) assumptions modify priors (e.g., conservative source prior).

## 3. The revision operator $U_\theta$

$$
B_t=U_\theta\big(B_{t-1},\;E_t,\;R_t,\;\mathcal W_{t\mid t-1}\big)
$$

executed as six deterministic stages with learned components only where marked:

```mermaid
flowchart TB
  A["1 Predict: B_t|t-1 = Trans(B_t-1) from PWM"] --> B["2 Evidence increment: delta psi over touched clusters"]
  B --> C["3 Combine: posterior = prior times increment"]
  C --> D["4 Conflict test: Bayes-factor test on support groups"]
  D --> E["5 Hypothesis management: spawn, prune, branch"]
  E --> F["6 Uncertainty and questions update"]
  F --> G["B_t"]
  D -- "conflict" --> H["Conflict record created, tier escalation request"]
  H --> E
```

### Stage 1 — Predict
For each entity, PWM supplies the prior $p(\mathbf s^k_t\mid\mathbf s^k_{t-1},a_t,\Delta t)$ and induced prior over propositions (static properties persist with persistence probability $\gamma^k$, e.g., category persists with $\gamma\approx1$; state attributes decay). This yields $B_{t|t-1}$ with *inflated uncertainty* proportional to $\Delta t$ and to PWM's own predictive variance.

### Stage 2 — Evidence increment (avoiding double counting)
Posterior from epoch $t-1$ already contains earlier evidence. The new epoch's contribution to cluster $c$ (which may include earlier items) is the **marginal contribution**:

$$
\Delta\psi_c(y)=\psi_c\big(\mathcal I_c^{\mathrm{old}}\cup\mathcal I_c^{\mathrm{new}}\big)(y)-\psi_c\big(\mathcal I_c^{\mathrm{old}}\big)(y).
$$

Hence a new item dependent on old ones adds *less* than an independent item; an exact-duplicate adds *zero* (it never enters). For **static** entities (identity transition, no forgetting) the cumulative result equals set-recomputation from the ledger exactly — this is the order-invariance guarantee. For **dynamic** entities old evidence has been propagated through the transition kernel, so the increment uses a discounted $\mathcal I^{\mathrm{old}}$ and is an approximation, tested but not guaranteed.

### Stage 3 — Combine
$$
\log p_t(y)=\log p_{t\mid t-1}(y)+\sum_{c\in\text{touched}}\Delta\psi_c(y)+\sum_{h\in\text{touched}}\varsigma_h\Delta\chi_h(y)-\log Z,
$$
then the Dirichlet strength: $\alpha_0^k\leftarrow \gamma_\alpha\,\alpha_{0,t\mid t-1}^k+\kappa\,n^{k}_{\mathrm{eff,new}}\,\bar\iota-\xi\,\mathrm{conflict\_mass}$, floored at the prior strength. The Dirichlet mean is the posterior of the log-linear combination; the strength expresses epistemic confidence.

### Stage 4 — Conflict test
Described in file 10: Bayes-factor between "single-cause" and "split" explanations. Conflict records are created *before* any averaging collapses the disagreement.

### Stage 5 — Hypothesis management
* **Spawn:** new category/entity/identity hypothesis when (i) the OPEN-class likelihood exceeds the best known-class likelihood, or (ii) conflict test favours the split model with Bayes factor above threshold, or (iii) PWM surprise indicates a change-point. New hypotheses start with prior mass $\epsilon_{\mathrm{spawn}}$ (not zero — hypotheses must be *revivable*).
* **Branch:** if two hypotheses each retain posterior mass > 0.2 *and* a conflict record is open, they are kept as separate branches (not merged into an average).
* **Prune:** branches with posterior < $10^{-3}$ for $T_{\mathrm{prune}}$ epochs are archived (not deleted; recoverable from ledger).

### Stage 6 — Uncertainty and questions
Update $\mathcal U$; add/close questions; update the *decision-relevance score* of each question (expected decision change if resolved, from VCC).

## 4. Required update behaviours and how each is realised

| Behaviour | Realisation |
|-----------|-------------|
| **Strengthen** | Increment with consistent, independent, reliable evidence: margin ↑, $\alpha_0$ ↑ |
| **Weaken** | Increment opposing current leader: margin ↓ |
| **Preserve** | **Exact null:** items with $\tilde{\boldsymbol\ell}\approx 0$ (uninformative, gated, duplicate) produce $\Delta\psi=0$ and leave beliefs unchanged; a *preservation certificate* is logged. Also, "belief inertia" from a high-strength prior naturally resists weak evidence. |
| **Revise** | Leader changes when accumulated increments exceed prior margin; recorded with the *revision cause* (which cluster/item flipped it) |
| **Introduce** hypothesis | Stage 5 spawn |
| **Maintain conflicting** | Branches with open conflict records |
| **Increase uncertainty** | Conflict, reduced trust, unmodelled-surprise, time elapsed (transition inflation) — all lower $\alpha_0$ or widen state covariance |
| **Decrease uncertainty** | Consistent independent evidence; resolution of conflict |
| **Abstain** | Not a belief operation: DAG output when sufficiency/risk criteria fail |

**No monotone confidence growth:** confidence $=$ Dirichlet strength normalised with conflict and surprise penalties, which can decrease. **No forced change:** null evidence leaves $B$ bitwise unchanged (for the evidence part). **No independence assumption:** all combination goes through clusters and relation samples.

## 5. Belief transition diagram (proposition lifecycle)

```mermaid
stateDiagram-v2
  [*] --> UNASSESSED
  UNASSESSED --> TENTATIVE: first evidence
  TENTATIVE --> SUPPORTED: margin above support threshold and n_eff sufficient
  TENTATIVE --> TENTATIVE: weak or null evidence
  SUPPORTED --> SUPPORTED: consistent evidence (strengthen) or null evidence (preserve)
  SUPPORTED --> CONTESTED: conflict test positive
  TENTATIVE --> CONTESTED: conflict test positive
  CONTESTED --> BRANCHED: both hypotheses retain mass
  CONTESTED --> SUPPORTED: conflict resolved in favour of leader
  CONTESTED --> REVISED: conflict resolved in favour of alternative
  BRANCHED --> REVISED: one branch collapses
  BRANCHED --> SUPPORTED: one branch collapses to leader
  SUPPORTED --> REVISED: accumulated opposing evidence flips leader
  REVISED --> SUPPORTED: re-established
  SUPPORTED --> STALE: time since evidence exceeds persistence horizon
  STALE --> TENTATIVE: uncertainty re-inflated
  SUPPORTED --> RETRACTED: supporting evidence retracted
  TENTATIVE --> RETRACTED: supporting evidence retracted
  RETRACTED --> TENTATIVE: recomputed from remaining ledger
```

## 6. Order semantics

| Entity class | Transition | Evidence integration order | Guarantee |
|--------------|-----------|---------------------------|-----------|
| `EXCHANGEABLE` (static) | identity, $\gamma=1$ | Set function over canonical items | **Structural:** permutation invariance, duplicate invariance |
| `ORDERED` (dynamic) | learned transition | Filter: later epochs weigh more via transition; within an epoch still a set | Within-epoch invariance structural; across-epoch order sensitivity is *intended* and tested |

PWM's **dynamics classifier** (binary, calibrated, trained on world-model data) sets this flag per entity; uncertain ⇒ treated as `ORDERED` (conservative: no unwarranted exchangeability).

## 7. Neural components of $U_\theta$ ("what is learned")

* *Calibration gate:* a small MLP maps (margin, $n_{\mathrm{eff}}$, conflict mass, surprise, entity class) to the coefficients $(\gamma_\alpha,\kappa,\xi)$ of the Dirichlet-strength update. Trained on belief-trajectory supervision (file 18). Bounded and monotone in documented directions (more conflict ⇒ lower strength) via constrained parameterisation.
* *Spawn threshold calibration:* logistic head for spawn/branch decisions.

Everything else in $U_\theta$ is *inference rules*. Deliberately: the Stage 1C and Evidence-system findings show learned recurrent state replacing explicit inference generalises worse; here, learned parts are small, bounded and replaceable by fixed defaults (the fixed-default variant is a mandatory ablation).

## 8. Interfaces

* **In:** `B_{t-1}`, `EvidencePosterior`, `RelationGraph`, `PredictedState`, `ConflictCandidates`.
* **Out:** `B_t`, `RevisionRecord{cause, changed_props, preserved_props, spawned, pruned, conflicts_opened}`, `Questions`.
* Schema: file 20.

## 9. Limitations

* Dynamic-entity incremental update is approximate.
* Branch count is bounded; pathological multi-hypothesis scenes lose low-mass branches (archived, recoverable).
* The OPEN-class likelihood is hard to calibrate; open-set claims require dedicated validation.
