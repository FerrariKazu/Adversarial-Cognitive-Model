# 18 — Mathematical Objective Specification

## 1. Responsibility allocation (the master table)

Every behaviour is assigned to exactly one primary mechanism type. **S** = structural constraint (code, no loss); **I** = probabilistic inference rule; **L** = supervised loss; **U** = self-supervised loss; **P** = decision policy (trained by distillation/RL against a decision-theoretic target).

| Behaviour | Type | Mechanism | Loss? |
|-----------|------|-----------|-------|
| Exact-duplicate invariance | **S** | Hash canonicalisation | none |
| Verified-untrusted invariance | **S** (conditional) | Gate with certificate | none |
| Permutation invariance (static) | **S** | Set function over clusters | none |
| Unknown provenance stays unknown | **S** | Tri-state fields | none |
| Dependence discount for known clusters | **I** | $1/(1+(n-1)\rho)$ formula | none |
| Relation marginalisation | **I** | Sampling | none |
| Entity assignment given likelihoods | **I** | Sinkhorn / CRP | none (likelihoods learned) |
| Predict–update filtering | **I** | Precision-additive update | ELBO trains components |
| Evidence semantics ($\ell$ = log-likelihood) | **L** | $\mathcal L_{\mathrm{ev}}$ | yes |
| Belief quality | **L** | $\mathcal L_{\mathrm{belief}}$, $\mathcal L_{\mathrm{traj}}$ | yes |
| Pair relations, strength, information | **L** | $\mathcal L_{\mathrm{rel}}$, $\mathcal L_{\mathrm{info}}$ | yes |
| Reliability axes | **L** | $\mathcal L_{\mathrm{q}},\mathcal L_{\iota},\mathcal L_\tau$ | yes |
| Near-duplicate / redundancy consistency | **L** (on $\rho$ only) + **S** for exact | $\mathcal L_{\mathrm{red}}$ | yes |
| Complementarity | **L** | $\mathcal L_{\chi}$ | yes |
| Contradiction preservation | **S** (no-averaging rule) + **L** for explanation | $\mathcal L_{\mathrm{conf}}$ | yes (explanation heads only) |
| Calibration | **L** post-hoc | $\mathcal L_{\mathrm{cal}}$ + conformal | yes (calibrators) |
| Visual representation | **U** + **L** | $\mathcal L_{\mathrm{mv}},\mathcal L_{\mathrm{mask}}$ | yes |
| Object association | **L** + **I** | $\mathcal L_{\mathrm{assoc}}$ | yes |
| World model | **U** (ELBO) | $\mathcal L_{\mathrm{wm}}$ | yes |
| Counterfactual consistency | **L**/regulariser | $\mathcal L_{\mathrm{cf}}$ | yes (sim only) |
| Acquisition choice | **P** | $\mathcal L_{\mathrm{VOI}}$ distillation | yes (policy) |
| Compute allocation | **P** | $\mathcal L_{\mathrm{cmp}}$ distillation | yes (policy) |
| Decision thresholds | **I**/statistical | conformal risk control | none |

## 2. Loss definitions

Let the training episode contain canonical items $\mathcal E=\{e_i\}$, label $y^\star$ (if available), reference/teacher posterior $p^{\mathrm{ref}}(y\mid\mathcal E_S)$ for subsets $S\subseteq\mathcal E$, and relation targets $R^\star$.

### 2.1 Task outcome
$$\mathcal L_{\mathrm{task}}=-\log\bar p_\theta(y^\star\mid\mathcal E)\qquad(\text{NLL of the relation-marginalised posterior})$$
*Target:* dataset labels. *Gradient:* aggregator, evidence heads. Never sole objective.

### 2.2 Evidence semantics
Item-level posterior $p_i(y)\propto p_{\mathrm{prior}}(y)\exp\tilde\ell_i(y)$:
$$\mathcal L_{\mathrm{ev}}=\mathbb E_i\big[\mathrm{KL}\big(p^{\mathrm{ref}}(y\mid o_i)\,\|\,p_i(y)\big)\big]\ \text{(teacher/reference)}\quad\text{or}\quad -\log p_i(y^\star)\ \text{(label)}.$$
This gives the log-evidence vector its meaning: *log-likelihood evidence under the declared regime*.

### 2.3 Belief-state supervision (extends V3)
Over random subsets $S$ (including duplicates, clusters, misleading items per generator):
$$\mathcal L_{\mathrm{belief}}=\mathbb E_{S}\Big[\mathrm{KL}\big(p^{\mathrm{ref}}(\cdot\mid\mathcal E_S)\,\big\|\,\bar p_\theta(\cdot\mid\mathcal E_S)\big)\Big].$$
*Target provenance:* **exact** (synthetic generator), **teacher-relative** (privileged teacher on real data). The reference class is logged with every term; mixed batches use separate normalisation per class. *Note:* V3 showed this loss is useful but insufficient: structural properties are never left to it.

### 2.4 Belief trajectory
$$\mathcal L_{\mathrm{traj}}=\mathbb E_{\sigma}\sum_{t=1}^{T}w_t\,\mathrm{KL}\big(p^{\mathrm{ref}}(\cdot\mid\mathcal E_{\sigma(1:t)})\,\|\,p_\theta(\cdot\mid B_t)\big)+\lambda_{\mathrm{order}}\,\mathbb E_{\sigma,\sigma'}\,d\big(B_T^{\sigma},B_T^{\sigma'}\big)\cdot\mathbf 1[\text{static}],$$
the second term penalises order dependence on **static** entities and is expected to be ≈0 by construction (a *monitor*, not a mechanism; if it is non-zero a structural bug exists). $\sigma$ are random orderings.

### 2.5 Association and identity
$$\mathcal L_{\mathrm{assoc}}=-\sum_u\log a_{u,k^\star(u)}+\lambda_{\mathrm{hn}}\,\mathcal L_{\mathrm{InfoNCE}}^{\text{hard-neg}}+\lambda_{\mathrm{new}}\,\mathrm{BCE}\big(a_{u,\text{new}},\mathbf 1[\text{instance unseen}]\big).$$
*Targets:* CO3D instance/sequence ids; hard negatives = same category, different instance; "new" = held-out instances. *Gradient:* proposal slots, appearance and geometry likelihood heads.

### 2.6 Relations
Pair head (same-cluster log-odds $\phi_{ij}$):
$$\mathcal L_{\mathrm{rel}}=\mathrm{BCE}\big(\sigma(\phi_{ij}),R^\star_{ij}\big)\text{ on labelled pairs}+\lambda_{\mathrm{unk}}\,\mathrm{KL}\!\big(\sigma(\phi_{ij})\,\|\,\mathrm{Bern}(0.5)\big)\text{ on ambiguous-by-design pairs}.$$
The second term keeps the head from over-confident output where the generator marks the relation as *unresolvable* (prevents learned certainty about unresolvable provenance).
Strength: $\mathcal L_\rho=-\log\mathrm{Beta}(\rho^\star_{\vartheta};\hat a,\hat b)$ where $\rho^\star_\vartheta$ is the measured error correlation for acquisition type $\vartheta$ (empirical-Bayes). Information head: $\mathcal L_{\mathrm{info}}=\mathbb E\big[(\hat\Gamma_\theta(S,j)-\Gamma^{\mathrm{teach}}(S,j))^2/\hat v+\log\hat v\big]$ (heteroscedastic regression).
*Gradient:* relation heads only; **no task-loss gradient** reaches them.

### 2.7 Reliability
$\mathcal L_{\mathrm q}=\mathrm{MSE}(\hat q,q^{\mathrm{known}})$ (controlled corruptions). $\mathcal L_\iota=\mathrm{Huber}(\hat\iota,\iota^{\mathrm{teach}})$. Trust: $\mathcal L_\tau=\mathrm{CE}$ of regime posterior against the generator regime (synthetic) or Beta-likelihood of observed correctness (real). **Forbidden target:** "reference model wrong" (M2 rule).

### 2.8 Redundancy consistency
For item sets with a known near-duplicate $o_j=\mathcal T(o_i)$:
$$\mathcal L_{\mathrm{red}}=\big\|\ \log\bar p(\cdot\mid\mathcal E\cup\{o_j\})-\log\bar p(\cdot\mid\mathcal E)\ \big\|_{1}\ \text{weighted by }1[\text{construction-certified}],$$
which drives $\hat\rho\to$ high for certified near-duplicates (gradient to the strength head/pair head, not to evidence heads). Exact duplicates incur zero by structure.

### 2.9 Complementarity
$$\mathcal L_\chi=\mathrm{KL}\Big(p^{\mathrm{ref}}(\cdot\mid\mathcal E_S)\,\|\,\mathrm{softmax}\big(\log p_{\mathrm{prior}}+\textstyle\sum_c\psi_c+\varsigma\chi_\theta\big)\Big)\ \text{on synergy-constructed sets},$$
plus $\lambda_0\|\chi_\theta\|^2$ on non-synergistic sets (forces $\chi\to0$ when no complementarity exists).

### 2.10 Contradiction
$\mathcal L_{\mathrm{conf}}=\mathrm{BCE}(\sigma(\hat\kappa-\kappa^\star),\mathbf 1[\text{injected conflict}])+\mathrm{CE}(w_{\mathrm{expl}},e^\star)$ on constructed conflicts with known cause. The no-averaging rule is structural; this loss trains the *explanation-weight heads* and threshold only.

### 2.11 Uncertainty calibration
Evidential regularisation: $\mathcal L_{\mathrm{evid}}=\sum_c(y_c-\hat p_c)^2+\frac{\hat p_c(1-\hat p_c)}{\alpha_0+1}+\lambda_{\mathrm{KL}}(t)\,\mathrm{KL}(\mathrm{Dir}(\tilde{\boldsymbol\alpha})\,\|\,\mathrm{Dir}(\mathbf 1))$ (misleading-evidence mass removed). Post-hoc: $\mathcal L_{\mathrm{cal}}=-\log p_{\mathrm{cal}}(y^\star)$ on `CAL` w.r.t. calibrator parameters only. Calibration quality (ECE, coverage) is *measured*, not minimised through backbone gradients.

### 2.12 World model (ELBO)
$$\mathcal L_{\mathrm{wm}}=\sum_{t,k}\Big[-\log p_\theta(\mathbf u_{t}^{k}\mid\mathbf s_t^{k})+\beta\,\mathrm{KL}\big(q_\phi(\mathbf z_t^k)\,\|\,p_\theta(\mathbf z_t^k\mid\mathbf h_t^k)\big)\Big]+\lambda_{\mathrm{H}}\sum_{h=2}^{H}\big[-\log p_\theta(\mathbf u_{t+h}\mid\text{open-loop rollout})\big]+\lambda_{\mathrm{ev}}\mathcal L_{\mathrm{event}}+\lambda_{\mathrm{dyn}}\mathrm{BCE}(\varpi,\text{static}^\star).$$
Free-bits $\ge1$ nat per entity; open-loop multi-step term (latent overshooting) trains long-horizon uncertainty.

### 2.13 Counterfactual consistency (simulation only)
$$\mathcal L_{\mathrm{cf}}=\underbrace{\|\mathrm{roll}(\mathrm{do}(x^{\mathrm{fact}}))-\mathrm{roll}(\cdot)\|}_{\text{null intervention}}+\underbrace{\|\mathbf s^k_{\mathrm{do}(x^l)}-\mathbf s^k\|\ \text{for }l\notin\mathrm{anc}(k)}_{\text{locality}}+\underbrace{\mathrm{NLL}\big(\text{sim counterfactual}\mid\text{model}\big)}_{\text{where SCM known}}.$$

### 2.14 Active acquisition and compute (policies)
$\mathcal L_{\mathrm{VOI}}$ as in file 12 §8. Compute controller:
$$\mathcal L_{\mathrm{cmp}}=\sum_{\text{tiers }\kappa}\ \mathrm{CE}\big(\kappa^{\mathrm{oracle}},\pi_\kappa\big)\cdot\big(1+\eta\,\mathbf 1[\kappa<\kappa^{\mathrm{oracle}}]\big)+\lambda_{\mathrm g}\,\big(\hat g_\phi-g^{\mathrm{real}}\big)^2$$
with $\eta>0$ the under-allocation penalty. *Efficiency* is in the cost term of the oracle, not a regulariser on the model.

### 2.15 Visual and object representation
$\mathcal L_{\mathrm{mv}}$ (multi-view InfoNCE with pose-aware positives), $\mathcal L_{\mathrm{mask}}$ (CO3D masks, Dice+BCE), $\mathcal L_{\mathrm{geo}}$ (reprojection error of slot centres), $\mathcal L_{\sigma}$ (heteroscedastic Gaussian NLL for masked-token prediction).

## 3. Stage-wise objective composition

| Stage | Active losses | Frozen |
|-------|---------------|--------|
| 1 | $\mathcal L_{\mathrm{mv}}+\mathcal L_\sigma+\mathcal L_{\mathrm q}$ | backbone |
| 2 | $\mathcal L_{\mathrm{mask}}+\mathcal L_{\mathrm{geo}}+\mathcal L_{\mathrm{assoc}}$ | backbone, adapters (optional last-LR) |
| 3 | $\mathcal L_{\mathrm{rel}}+\mathcal L_\rho+\mathcal L_{\mathrm{info}}+\mathcal L_\iota+\mathcal L_\tau+\mathcal L_{\mathrm{red}}$ | encoder, EAE |
| 4 | $\mathcal L_{\mathrm{ev}}+\mathcal L_{\mathrm{belief}}+\mathcal L_{\mathrm{task}}+\mathcal L_\chi$ | encoder, EAE, relation heads |
| 5 | $\mathcal L_{\mathrm{traj}}+\mathcal L_{\mathrm{conf}}+\mathcal L_{\mathrm{evid}}$ | all earlier |
| 6 | $\mathcal L_{\mathrm{wm}}(+\mathcal L_{\mathrm{cf}}$ in 6b$)$ | encoder, EAE, ELA |
| 7 | $\mathcal L_{\mathrm{VOI}}+\mathcal L_{\mathrm{cmp}}$ | everything else |
| 10 | weighted sum, capped | structural code |
| 11 | $\mathcal L_{\mathrm{cal}}$ | all except calibrators |

Weights default 1.0 with sweeps on `VAL`; no weight tuned on `LOCKED_TEST`.

## 4. Gradient responsibilities (firewall table)

| Loss | Gradients reach | Blocked from |
|------|-----------------|--------------|
| $\mathcal L_{\mathrm{task}}$ | aggregator $\delta$, evidence heads | relation heads, encoder |
| $\mathcal L_{\mathrm{ev}},\mathcal L_{\mathrm{belief}}$ | evidence heads, $\delta,\chi$ | relation heads, association |
| $\mathcal L_{\mathrm{rel}},\mathcal L_\rho,\mathcal L_{\mathrm{info}}$ | relation heads | evidence heads |
| $\mathcal L_{\mathrm{assoc}}$ | proposal/association heads | evidence heads |
| $\mathcal L_{\mathrm{wm}}$ | PWM | association (stop-grad on $a$), evidence heads |
| $\mathcal L_{\mathrm{VOI}},\mathcal L_{\mathrm{cmp}}$ | policy networks only | ELA, BSM, PWM |
| $\mathcal L_{\mathrm{cal}}$ | calibrators only | everything else |

Rationale: relations are inferred from acquisition-valid features and must not be tuned to help classification (which would smuggle similarity back in); the policy must treat inference as environment; calibrators must not distort representations.

## 5. Target provenance register

Each training example carries `{target_type ∈ {EXACT_REF, TEACHER_REL, LABEL, CONSTRUCTED, WEAK, SELF, GEOM, HUMAN, SIM}, generator_id/teacher_id, split, natural_or_perturbed}`. Losses with mixed batches log per-type values; reports state which types supported each claim. Reference-model confusion examples additionally carry `natural` vs `perturbed` and are *never* converted into reliability labels.

## 6. Statistical validity notes (carry-forward from V3 corrections)
* Posterior-quality metrics are valid only against **exact** references; teacher-relative quality is reported as agreement with the teacher, not as accuracy.
* Confidence intervals: paired bootstrap over *sequences* (not frames), clustered by object id; no pooling across stages.
* Multiple comparisons: preregistered primary metrics; others exploratory.
* Differences are reported with CIs; claims of improvement require CI exclusion of zero *or* a pre-specified non-inferiority margin.
