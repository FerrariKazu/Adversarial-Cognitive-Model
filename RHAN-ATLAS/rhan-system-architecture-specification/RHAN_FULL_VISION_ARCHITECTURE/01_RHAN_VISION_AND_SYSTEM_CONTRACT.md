# 01 — RHAN Vision and System Contract

## 1. The vision, stated operationally

A conventional perception model computes $\hat y = f_\theta(x)$ and reports $\max_y p(y\mid x)$ as confidence. RHAN instead maintains

$$
B_t \;=\; \Phi\big(\mathcal L_t,\; \mathcal R_t,\; \mathcal W_t\big),
$$

where $\mathcal L_t$ is the **evidence ledger** (all evidence items with provenance), $\mathcal R_t$ is the **relation graph** over those items, and $\mathcal W_t$ is the **world-model state**. $\Phi$ is a deterministic-given-samples inference procedure. Nothing in $B_t$ exists that cannot be traced to entries in $\mathcal L_t$, to a relation hypothesis in $\mathcal R_t$, or to a world-model prediction labelled as such.

## 2. The twelve questions RHAN must be able to answer about its own evidence

| # | Question | Where answered |
|---|----------|----------------|
| 1 | What was observed? | OBM Observation Records |
| 2 | What do the observations represent? | ENC tokens → EAE entity hypotheses |
| 3 | Which observations refer to the same entity? | EAE association posterior |
| 4 | Which observations overlap in information? | ERP overlap relation |
| 5 | Which provide complementary information? | ERP complementarity relation |
| 6 | Which sources may share errors? | ERP shared-source / dependence posterior |
| 7 | Which observations are unreliable? | ELA reliability decomposition |
| 8 | Which contradict existing beliefs? | BSM conflict records |
| 9 | What remains unknown? | BSM unresolved-question queue |
| 10 | What additional information would help? | VCC value-of-information |
| 11 | How should beliefs change with new evidence? | BSM revision operator |
| 12 | What may happen next, and when should RHAN abstain? | PWM + DAG |

## 3. System contract — what RHAN promises

**C1 (Identity honesty).** Two observations are treated as the *same observation* only if their content hashes match under the canonicalisation rule. Visual similarity never establishes identity.

**C2 (Provenance honesty).** Any provenance field that was not supplied or independently verified is stored as `UNKNOWN`. No downstream component may substitute a default value without recording the substitution as an *assumption* with its own uncertainty.

**C3 (Epistemic labelling).** Every state cell in the belief or world-state has a status in {OBSERVED, INFERRED, PREDICTED, HYPOTHETICAL} and a pointer to its supporting computation.

**C4 (Traceability).** Every output (answer, abstention, request) is accompanied by an evidence accounting: the set of ledger entries with positive or negative marginal contribution to the decision, computed by *actual leave-out recomputation*, not attention weights.

**C5 (Revisability).** Retraction of any observation, source trust verdict, or relation hypothesis leads to recomputation of all derived beliefs and memories that depended on it.

**C6 (Calibrated abstention).** RHAN may abstain; abstention is a first-class output with a reason code drawn from {INSUFFICIENT_EVIDENCE, UNRESOLVED_CONFLICT, UNKNOWN_PROVENANCE, OUT_OF_DISTRIBUTION, BUDGET_EXHAUSTED, RISK_THRESHOLD}.

**C7 (Separation of confidence and sufficiency).** High posterior probability alone never authorises an action (see file 16).

**C8 (Claim honesty).** Capabilities are reported with their claim level (C0–C5, file 27 / file 24). The system exposes a *capability manifest* at runtime listing which modules are active and their validated levels.

## 4. What RHAN refuses to do (non-goals)

* It is **not** a language model with a vision adapter. Text is one modality of evidence, handled by a text encoder into the same Evidence Token Interface; no autoregressive LLM sits at the centre.
* It is **not** a feature-aggregation classifier. A DeepSets-type aggregator exists only as a *component and a baseline* inside the ELA.
* It does **not** use attention weights as explanations, reliability, or causality.
* It does **not** treat reference-model mistakes as objective reliability labels (the M2 lesson).
* It does **not** infer statistical dependence from embedding similarity.
* It does **not** claim causal answers when the causal structure is unidentified; it returns an `UNIDENTIFIED` tag.

## 5. Operating modes

| Mode | Description | Required subsystems |
|------|-------------|---------------------|
| **Passive-static** | A fixed set of observations of a static scene/object is supplied (e.g., CO3D views) | ENC, OBM, EAE, ERP, ELA, BSM, DAG |
| **Passive-streaming** | Observations arrive over time; scene may change | + PWM |
| **Active-retrieval** | RHAN requests more views from a finite pool (user, dataset) | + VCC |
| **Active-embodied** | RHAN controls a camera/platform/simulator | + VCC with action model |
| **Counterfactual** | Query under hypothetical intervention | + PWM with causal layer |

Modes are strictly nested; each lower mode must remain functional when higher subsystems are disabled (graceful degradation, §6).

## 6. Graceful degradation contract

| Missing/disabled | Behaviour |
|------------------|-----------|
| PWM | Belief update uses identity transition for static entities; dynamic entities flagged `TRANSITION_UNKNOWN`; no predictions emitted |
| VCC | No active requests; DAG may only ANSWER/ABSTAIN/ESCALATE; fixed compute tier T1 |
| Learned relation heads | Fall back to deterministic relations only (exact identity + metadata acquisition); dependence prior set to *conservative* (all same-session items form one cluster) |
| Provenance metadata | Relations needing it become `UNKNOWN`; ELA uses the conservative cluster prior; sufficiency score penalised |
| Any non-RGB modality | Evidence from that modality simply absent; `MISSING_MODALITY` recorded; no imputation of evidence |
| Entity association | Falls back to sequence-level single-entity assumption, flagged as an *assumption* in the trace |

## 7. Governance constraints inherited from research history

1. Historical research artifacts are **read-only**. This dossier does not modify them.
2. Exposed test sets are **not** used for any new confirmatory claim. Every new confirmatory claim requires a fresh, preregistered, locked evaluation split.
3. The Stage 1D M2 pilot is **not** confirmatory. M2-type conditions may be used for *development* with the label `DEVELOPMENT_CONDITIONAL` until the preregistration amendment is approved.
4. The dossier may *describe* data and experiments required in the future; **it does not authorise** their acquisition or execution. Each such item is marked `REQUIRES_AUTHORISATION`.

## 8. Success in one sentence

RHAN succeeds when, on unseen sequences, objects and domains, it (i) classifies and identifies at least as well as the strongest simple baseline, (ii) is *better* at knowing when it should not answer, (iii) provably ignores duplicates and verified-untrusted content, (iv) discounts dependent evidence in proportion to validated dependence, (v) revises beliefs sensibly under contradiction and surprise, and (vi) can show, from recorded computation, exactly why.
