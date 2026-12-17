# 09 — Uncertainty and Reliability

## 1. Principle

RHAN distinguishes **five kinds of uncertainty** and **three kinds of reliability**, because they require different responses: *more data*, *a different source*, *a different viewpoint*, *a disambiguation of identity*, or *abstention*.

## 2. Uncertainty decomposition (additive by the chain rule)

Let $\theta$ denote model parameters (epistemic ensemble), $\mathcal A$ the association/identity hypotheses, $\mathcal C$ the relation/partition hypotheses, and $y$ the proposition value. The total predictive entropy of the belief is

$$
\underbrace{H[y\mid\mathcal E]}_{\text{total}}=\underbrace{\mathbb E_{\mathcal A,\mathcal C,\theta}\,H[y\mid\mathcal A,\mathcal C,\theta,\mathcal E]}_{\text{aleatoric}}+\underbrace{I(y;\mathcal A\mid\mathcal E)}_{\text{state / identity}}+\underbrace{I(y;\mathcal C\mid\mathcal A,\mathcal E)}_{\text{relation / provenance}}+\underbrace{I(y;\theta\mid\mathcal A,\mathcal C,\mathcal E)}_{\text{epistemic}}.
$$

| Component | Meaning | Estimator | Reducible by |
|-----------|---------|-----------|--------------|
| **Aleatoric** | Irreducible ambiguity given the evidence (e.g., intrinsically symmetric object) | Mean entropy over samples | Nothing (but a different view can *change* the problem) |
| **State/identity** | Uncertainty about *which entity* the evidence is about | Mutual information between $y$ and association samples (Gumbel–Sinkhorn, $S$ draws) | Geometry, additional views, tracking |
| **Relation/provenance** | Uncertainty about dependence structure | Mutual information between $y$ and partition samples | Metadata, provenance verification |
| **Epistemic** | Model uncertainty | Ensemble of $K=4$ adapter sets + Dirichlet mutual information $I=-\sum_c\frac{\alpha_c}{\alpha_0}\big[\log\frac{\alpha_c}{\alpha_0}-\psi(\alpha_c+1)+\psi(\alpha_0+1)\big]$ | More training data, in-domain labelled examples |
| **Predictive** (world model) | Uncertainty about *future* states | Particle spread + learned variance + ensemble (file 11) | Observation, shorter horizon |

Each component is stored per proposition in $\mathcal U_t$ and drives different VCC actions (file 12): high identity-uncertainty → viewpoints with geometric discrimination; high relation-uncertainty → request provenance; high epistemic → escalate/abstain (OOD); high aleatoric → no point acquiring the same type of observation.

## 3. Uncertainty propagation

Sampling-based and analytic propagation, per stage:

1. **Encoder:** token $\boldsymbol\sigma$ and ensemble variance → carried in ETI.
2. **Association:** sampled assignments ($S_A$ draws) each induce a different set of entity-attributed tokens.
3. **Evidence:** $g_\theta$ is evaluated under each ensemble member ($K=4$) and each assignment sample.
4. **Relations:** each evaluation uses a partition sample.
5. **Aggregation:** posterior per $(\text{assignment},\text{partition},\text{ensemble})$ triple; because the full product is large ($S_A\cdot S\cdot K$), RHAN uses **paired quasi-random sampling** of $N_{\mathrm{MC}}=32$ joint draws (T1), 128 (T2). The mixture of the resulting posteriors is $\bar p$, and the decomposition above is evaluated on the same draws.
6. **Belief:** Dirichlet strength derived from $\bar p$ and $n_{\mathrm{eff}}$; geometric posteriors propagate via unscented transform ($2d+1$ sigma points).
7. **World model:** particles/ensembles carry the uncertainty into predictions.

## 4. Reliability decomposition and its estimation

(See file 06 §3.) The key requirement is that **each reliability axis has a separate, defined, supervised target**:

| Axis | Target for training | Real-data grounding |
|------|---------------------|---------------------|
| Quality $q$ | Known degradation parameters (synthetic corruptions applied to real images — *known by construction*); deterministic image statistics (Laplacian variance, saturation fraction); human ratings on a sample | Applying controlled corruptions to real CO3D frames yields real-image quality labels without pretending they exist natively |
| Informativeness $\iota$ | Teacher-posterior information gain of the item about the proposition | Privileged teacher with all views; model-relative |
| Trust $\tau$ | Empirical source error rates on labelled episodes (Beta); verified verdicts | Provenance memory; requires episodes with ground truth |

### 4.1 Reliability is not confidence
Test (file 24): on a held-out set containing (a) clear, uninformative views, (b) degraded informative views, (c) clear informative views from misleading sources, the reliability heads must separate (a),(b),(c) *beyond* what posterior confidence alone can, measured by incremental AUC of reliability features over confidence for predicting the item's marginal usefulness. If incremental AUC CI includes zero, the reliability component fails its gate and is replaced by confidence-agnostic defaults (flat $\iota$, memory-only $\tau$).

### 4.2 The M2 lesson
A reference model's *mistake* on a view is not an objective reliability label: the view may be informative and the reference model weak. Reference-confusing observations are used (a) as **stress tests**, and (b) with *separate natural vs. perturbed* tags. Reliability targets are never defined as "reference model misclassifies." This is a hard rule in training-data construction (file 17).

## 5. Calibration

* **Calibration targets:** (i) class posteriors (NLL, ECE with adaptive bins, classwise ECE, Brier), (ii) selective-prediction (risk–coverage curves, AURC), (iii) entity-association probabilities (ECE on correct-association), (iv) relation probabilities (ECE on synthetic and verified relations), (v) world-model predictive intervals (coverage), (vi) existence probability.
* **Methods:** vector/temperature scaling per (modality, compute tier) on a *calibration split disjoint from training and test*; Dirichlet-calibration for multi-class; isotonic for binary relation heads; **split-conformal prediction sets** over the final posterior with finite-sample marginal coverage guarantee *under exchangeability between calibration and deployment*. Under distribution shift, coverage is **not** guaranteed; the system monitors drift (below) and reports the nominal coverage as `UNVALIDATED_UNDER_SHIFT`.
* **Adaptive stopping caveat:** observations acquired by RHAN's own policy are *selected*; calibration is validated **under the acquisition policy** (calibration set generated by running the policy), not only on random subsets.

## 6. OOD and drift monitoring

* Epistemic uncertainty (ensemble disagreement), token-space Mahalanobis distance to training feature statistics, and OPEN-class likelihood supply a calibrated OOD score.
* Monitor reliability-diagram drift in a sliding window of labelled feedback; trigger recalibration or *capability downgrade* (the capability manifest lowers a claim level to `UNVALIDATED_UNDER_SHIFT`).

## 7. Interfaces

* **Out of ELA/BSM:** `UncertaintyReport{aleatoric, identity, relation, epistemic, predictive, total, N_mc, calibrated:bool, calibrator_version}`.

## 8. Limitations

* The decomposition's relation term is only as meaningful as the partition posterior is calibrated.
* Epistemic estimates from a 4-member adapter ensemble over a shared frozen backbone under-represent backbone uncertainty.
* Conformal guarantees are marginal and assume exchangeability.
