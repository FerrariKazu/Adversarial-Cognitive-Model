# 06 — Evidence Intelligence Architecture (ELA)

> This is the central RHAN subsystem. It converts observations into *evidence items*, estimates their reliability, combines them under the relation graph, and records what influenced which belief.

## 1. Pipeline

```mermaid
flowchart LR
  OR["Canonical Observation Records"] --> EH["Evidence heads g_theta (per item, no cross-item access)"]
  EAE["Entity association a_u,k"] --> EH
  PWM["Predicted entity state"] --> EH
  EH --> EI["Evidence items: l plus, l minus, uncertainty"]
  OR --> RH["Reliability heads: quality, informativeness"]
  MEM[("Provenance memory: source trust")] --> TR["Trust estimator"]
  RH --> RM["Regime mixture"]
  TR --> RM
  EI --> RM
  RM --> LEV["Reliability-adjusted log-evidence"]
  ERP["Relation graph samples"] --> AGG["Cluster-aware aggregator psi"]
  LEV --> AGG
  AGG --> CMP["Complementarity term chi"]
  CMP --> POST["Evidence posterior (per relation sample)"]
  POST --> MARG["Relation marginalisation"]
  MARG --> OUT["Posterior + accounting + sufficiency inputs"]
  AGG --> ACC["Evidence accounting (leave-out)"]
  ACC --> OUT
```

## 2. Evidence item formation

For canonical observation $i$, associated with entity $k$ with weight $a_{ik}$, and for each proposition $\pi$ queried about entity $k$ (category, attribute, relation, existence, identity):

$$
\mathbf z_i^{\pi}=g_\theta\big(\mathbf T_i^{(k)},\;\mathbf s^k_{t|t-1},\;\mathbf m_i,\;\pi\big)\in\mathbb R^{\lvert\mathcal Y_\pi\rvert}
$$

where $\mathbf T_i^{(k)}$ is the token subset attributed to entity $k$ by the slot mask (*soft-masked*, not attention-weighted evidence) and $g_\theta$ is a small cross-attention readout (2 layers, 4 heads, $d=384$) with a proposition query.

**Constraint (structural):** $g_\theta$ receives the observation's own tokens, the entity's *predicted* state, and nothing from other evidence items. This is how redundancy/dependence is kept in ERP and ELA — not smuggled into the evidence head (the failure mode of recurrent/graph models in Evidence-system V1/V2).

The raw output $\mathbf z_i^{\pi}$ is interpreted as a **log-likelihood vector** (up to an additive constant): $\mathbf z_i^{\pi}(y)\propto\log p(o_i\mid y,\text{reliable regime})$. This semantic interpretation is *supervised* (file 18, $\mathcal L_{\mathrm{ev}}$): the head has a defined meaning, as required by the lesson "no component whose output lacks defined semantic meaning."

## 3. Reliability: three distinct quantities

| Quantity | Symbol | Definition | Primary estimator | Target source |
|----------|--------|------------|-------------------|---------------|
| **Quality** | $q_i\in[0,1]^4$ | Observational condition: sharpness, exposure, resolution, visible fraction | Quality head on ETI + image statistics | Synthetic degradations with known parameters (Stage 3), human annotation sample, deterministic image statistics |
| **Informativeness** | $\iota_i^\pi\in[0,1]$ | Fraction of attainable evidence about $\pi$ that $o_i$ carries: $\iota=I(y;o_i)/H(y)$ capped | Information head | Teacher posterior: $\mathrm{KL}\big(p_{\mathrm{teach}}(y\mid o_i)\,\|\,p_{\mathrm{prior}}\big)/\log\lvert\mathcal Y\rvert$ |
| **Trust** | $\tau_i\in[0,1]$ | Probability that the *source/process* is in a faithful regime (not systematically misleading) | Provenance memory posterior + trust head | Empirical source accuracy on labelled episodes (Beta posterior), verified verdicts |

These are **independent axes**: *a clear but uninformative image* has $q\approx1,\iota\approx0$; *a degraded but informative image* has $q$ low, $\iota$ moderate; *a clear, informative image from a misleading source* has $\tau\approx0$. A scalar "reliability" would collapse them and is **not used**.

Confidence (posterior max) is **never** used as reliability. Reliability heads are trained against separate targets, and their calibration is separately tested.

## 4. Regime mixture likelihood

Each evidence item is generated under a latent regime $r_i\in\{\mathsf R,\mathsf D,\mathsf M,\mathsf U\}$:

| Regime | Meaning | Likelihood of $o_i$ given truth $y$ |
|--------|---------|-------------------------------------|
| $\mathsf R$ | Reliable | $p_{\mathsf R}(o_i\mid y)\propto\exp \mathbf z_i(y)$ |
| $\mathsf D$ | Degraded | $\propto\exp\big(\mathbf z_i(y)/T_i\big)$ with temperature $T_i=1+\lambda_q(1-q_i)\ge1$ (tempering reduces evidence strength) |
| $\mathsf M$ | Systematically misleading | $\propto\sum_{y'}C^{\mathsf M}_{y y'}\exp\mathbf z_i(y')$, with $C^{\mathsf M}$ a learned *confusion/permutation kernel* (source-type specific; non-identity) |
| $\mathsf U$ | Untrusted-uninformative | $p_{\mathsf U}(o_i\mid y)=p_{\mathsf U}(o_i)$ — **independent of $y$** |

The regime prior: $\pi_i(\mathsf R)=\tau_i\,\iota$-independent; precisely $\pi_i=(\pi_{\mathsf R},\pi_{\mathsf D},\pi_{\mathsf M},\pi_{\mathsf U})$ from a softmax head conditioned on $(q_i,\tau_i,\text{source-type})$, with the constraint $\pi_{\mathsf U}+\pi_{\mathsf M}\ge1-\tau_i-\epsilon$ (an explicit upper bound ties trust to non-faithful mass).

The reliability-adjusted log-evidence (relative to a null observation model) is

$$
\tilde{\boldsymbol\ell}_i(y)=\log\sum_{r}\pi_i(r)\,\frac{p_r(o_i\mid y)}{p_r(o_i\mid y_{\mathrm{null}})}.
$$

**Verified-untrusted gate (structural, conditional).** If the OR carries `VERIFIED_UNTRUSTED` *and* the gate precondition holds — formally, $p(o_i\mid y,\text{untrusted regime})=p(o_i\mid\text{untrusted})$ for all $y$, which is true when the untrusted source's output is independent of the world (e.g., randomised or experimenter-declared noise) — then $\pi_i(\mathsf U)=1$ and $\tilde{\boldsymbol\ell}_i\equiv0$ by construction, so insertion/removal leaves the posterior bitwise unchanged. If the precondition cannot be certified (e.g., the untrusted source is *adversarially informative* — correlated with the truth in a reversed way), the gate is **not** applied; instead regime $\mathsf M$ and the soft discount handle it, and the trace records `GATE_PRECONDITION_NOT_CERTIFIED`. This is exactly the V3.1 lesson: invariance holds *under the validated assumptions*.

## 5. Separate supporting and opposing evidence

For each item and each hypothesis $y\in\mathcal Y_\pi$, define the relative log-evidence

$$
s_i(y)=\tilde\ell_i(y)-\log\tfrac1{\lvert\mathcal Y\rvert}\textstyle\sum_{y'}e^{\tilde\ell_i(y')},\qquad
\ell^+_i(y)=\max(s_i(y),0),\quad \ell^-_i(y)=\max(-s_i(y),0).
$$

Both are stored in the ledger. Support and opposition are thus separately accounted: an item may *simultaneously* support $y_1$ and oppose $y_2$. The decision margin and the conflict test (file 10) use both channels.

## 6. Cluster-aware aggregation (dependence, redundancy)

Given a relation sample $\mathcal R^{(s)}$, which induces a partition $\mathcal C^{(s)}$ of canonical items into source clusters (file 07), and per-cluster dependence strengths $\rho_c\in[0,1]$:

$$
\psi_c(y)=\frac{1}{1+(n_c-1)\rho_c}\sum_{i\in c}\tilde\ell_i(y)\;+\;\delta_\theta\big(\{\tilde{\boldsymbol\ell}_i\}_{i\in c},\rho_c\big)_y
$$

**Derivation of the base term.** If item log-evidence errors within cluster $c$ are equicorrelated with correlation $\rho_c$ and common marginal variance, the variance of the sum scales as $n_c\sigma^2(1+(n_c-1)\rho_c)$, so the information carried is that of $n_{\mathrm{eff}}=n_c/(1+(n_c-1)\rho_c)$ independent items. Writing the sum of per-item evidence times $n_{\mathrm{eff}}/n_c$ gives the base term. Limits: $\rho_c=0\Rightarrow$ ordinary sum (conditional independence, the usual Bayesian product); $\rho_c=1\Rightarrow$ mean (a cluster of perfect copies counts as a single item). *Exact duplicates are removed by canonicalisation before this point; the formula covers near-duplicates and shared-source items where $\rho_c<1$.*

The residual $\delta_\theta$ is a small permutation-invariant set network (DeepSets-type) with a **zero-initialised, bounded output** ($\lVert\delta_\theta\rVert_\infty\le\epsilon_\delta=0.5$ nats) and zero for singleton clusters. It exists only to correct systematic departures from the equicorrelated-Gaussian assumption. It is admitted into the deployed system only if it *improves* validation posterior quality over $\delta_\theta\equiv0$ (beat-the-baseline gate).

Cluster contributions combine additively across clusters (clusters are, by construction, treated as conditionally independent given $y$):

$$
\log p^{(s)}(y\mid\mathcal E)=\log p_{\mathrm{prior}}(y)+\sum_{c\in\mathcal C^{(s)}}\psi_c(y)+\sum_{h\in\mathcal H_{\mathrm{cmp}}^{(s)}}\varsigma_h\,\chi_\theta(h)_y-\log Z^{(s)}.
$$

Here $\mathcal H_{\mathrm{cmp}}$ are complementarity hyperedges (§7).

## 7. Redundancy vs. dependence vs. complementarity: how they interact

A critical distinction — *information overlap is not the same as dependence*:

* **Dependence** $\rho$ is about *conditional correlation of errors given $y$*. It is what changes the likelihood product. Two independent-error views of a discriminative feature each add evidence even though they carry similar information; Bayes' rule says to multiply. (They are marginally dependent through $y$, which is fine.)
* **Overlap** $\omega_{ij}=1-I(y;o_j\mid o_i)/I(y;o_j)$ is a *diagnostic of marginal redundancy*. It is used for (i) value-of-information and sufficiency (counting *effective independent information*), and (ii) as an **audit signal**: high overlap with low estimated dependence is a *warning that the independence assumption may be wrong*; ELA then inflates the posterior over $\rho$ (re-estimates with a wider prior) and records `OVERLAP_DEPENDENCE_MISMATCH`.
* **Complementarity** $\varsigma$ identifies when evidence is useful *only jointly* (e.g., two views each ambiguous, together decisive). It adds the term $\chi_\theta$ over the hyperedge; $\chi_\theta$ is defined as the *joint-minus-sum correction*: $\chi_\theta(h)\approx\log p(o_h\mid y)-\sum_{i\in h}\log p(o_i\mid y)$, trained against teacher posteriors on multi-view constructions where joint information strictly exceeds the sum (file 18). Zero when $\varsigma=0$.

```mermaid
flowchart TB
  subgraph REL["Relations (from ERP)"]
    EX["Exact identity: deterministic merge"]
    DEP["Dependence rho_c: changes likelihood"]
    OVL["Overlap omega: diagnostic + sufficiency"]
    CMP["Complementarity varsigma: adds joint term"]
  end
  EX --> CAN["Canonical item set"]
  CAN --> AGG["Aggregator"]
  DEP --> AGG
  CMP --> AGG
  OVL --> SUF["Sufficiency and VOI"]
  OVL --> AUD["Mismatch audit"]
  DEP --> AUD
  AGG --> POST["Posterior"]
```

## 8. Misleading-evidence resistance

Four layered defences, ordered from most to least structural:

1. **Gate** (when certified): removes verified-untrusted items exactly.
2. **Regime mixture** with $\mathsf M$ and $\mathsf U$: soft reduction of influence, learned, *evaluated against synthetic misleading-source generators* and real perturbations.
3. **Bounded cluster influence:** $\lVert\psi_c\rVert_\infty\le L_c$ with $L_c=L_{\max}\,\sigma(\text{trust-evidence-strength})$; a single cluster cannot supply unbounded log-evidence regardless of cluster size.
4. **Dominance test:** compute the leave-one-cluster-out posterior; if a single cluster with *uncertain trust* ($\mathrm{Var}[\tau_c]>v_{\max}$) *flips* the decision, raise `SINGLE_CLUSTER_DOMINANCE` — this reduces the sufficiency score and forces a VOI request for independent corroboration.

## 9. Evidence accounting

For every belief, the ELA records contributions computed by *actual recomputation*:

* **Leave-one-out:** $\Delta_i=\mathrm{KL}\big(\bar p\,\|\,\bar p_{-i}\big)$ and the signed margin change $m_i=\mathrm{margin}(\bar p)-\mathrm{margin}(\bar p_{-i})$.
* **Leave-one-cluster-out:** the same for clusters (needed because items in a cluster share contribution).
* **Shapley attribution** over clusters when $\lvert\mathcal C\rvert\le 12$ (exact, $2^{12}$ evaluations are cheap on the ledger posterior); Monte-Carlo permutation sampling (200 permutations) beyond.
* **Support/oppose lists:** the items with $\ell^+$ or $\ell^-$ above threshold for the decision-relevant hypotheses.

This is the only source for evidence explanations (file 21). Attention weights are never reported as contributions.

## 10. Sufficiency inputs (for DAG)

ELA outputs (used in file 16): effective independent evidence $n_{\mathrm{eff}}=\sum_c n_c/(1+(n_c-1)\rho_c)$, number of independent source clusters $\lvert\mathcal C\rvert$, coverage (viewpoint/attribute/modality), dominance flags, provenance completeness, and overlap/dependence mismatch flags.

## 11. Baseline and gate policy

* **Mandatory baseline in every experiment:** DeepSets over canonical items with mean aggregation of per-item posteriors/log-evidence (the "mean-feature LR / DeepSets" family), trained on identical data.
* **Admission gate:** any ELA component (cluster-aware aggregator, $\delta_\theta$, $\chi_\theta$, recurrent state, graph passes) is retained only if it beats the baseline on preregistered validation criteria: NLL, ECE, selective-risk AUC, and invariance tests, with paired bootstrap 95% CIs excluding zero in the favourable direction, **or** it provides a structural property the baseline lacks (e.g., exact invariance) at no more than 1 pp accuracy cost.
* Stage 1C taught that "evidence-aware" architecture is not evidence reasoning; this gate is how that lesson is enforced.

## 12. Interfaces

* **In:** canonical OR set, $a_{ik}$, $\mathcal R$ samples, provenance-memory posteriors, predicted prior.
* **Out:** `EvidenceItem[]`, `ReliabilityVector[]`, `EvidencePosterior{p_bar, per_sample, n_eff, flags}`, `EvidenceAccounting`.
* Schemas: file 20.

## 13. Limitations

* The equicorrelated-Gaussian derivation is an approximation; real dependence may be heterogeneous. $\delta_\theta$ and calibration of $\rho$ from empirical error correlation (file 07) mitigate but do not guarantee correctness.
* The regime mixture's $C^{\mathsf M}$ must be learned from examples of misleading sources; for unseen misleading mechanisms, defence 3–4 (bounds, dominance) are the fallback.
