# 16 — Decision and Action System (DAG)

## 1. Principle

The decision gate reads the belief state and *never modifies it*. It separates two different quantities:

* **Decision confidence** $\mathrm{Conf}(d)$: calibrated probability that decision $d$ is correct (or has high utility) given the belief.
* **Evidence sufficiency** $\mathbf S(B)$: whether the *evidence base* is adequate to *justify* acting — independent of how peaked the posterior is.

A confident model with a thin, dependent, conflicted, or provenance-unknown evidence base has high confidence and low sufficiency. The DAG requires both.

## 2. Supported decision types

| Type | Output | Belief inputs |
|------|--------|---------------|
| Classification | label + calibrated set | proposition: category of the target entity |
| Object identification | entity id / "new" / "unresolved" | identity hypotheses |
| Scene understanding | scene graph with per-edge beliefs and statuses | $\mathcal G_t$, entities |
| Grounded QA | answer + supporting evidence refs, or `UNKNOWN` | proposition lookup; question parsed to propositions (parser produces *queries*, not answers) |
| Prediction | distribution over future cells with horizon and tags | PWM |
| Active information request | `REQUEST` with VCC plan | questions, VOI |
| Abstention | `ABSTAIN` with reason code | sufficiency, conflict |
| Human escalation | `ESCALATE` with dossier (trace extract) | high stakes + insufficiency |
| Controlled-environment action | `ACT{action}` | belief + utility + safety |

**Grounded QA rule:** an answer must be assembled from propositions with status OBSERVED/INFERRED (or explicitly labelled PREDICTED/HYPOTHETICAL), each cited by id. If no proposition supports the question, the output is `UNKNOWN` — language generation never supplies facts.

## 3. Utility and expected-utility decision

$$
d^\star=\arg\max_{d\in\mathcal D}\ \mathbb E_{y\sim\bar p_{\mathrm{cal}}}\big[u(d,y)\big]-\lambda_{\mathrm{cost}}\,\mathrm{cost}(d),
$$
with $\mathcal D$ including ABSTAIN ($u_{\mathrm{abs}}$, cost of non-answer), ESCALATE ($u_{\mathrm{esc}}$, human cost), and REQUEST (VOI, file 12). $\bar p_{\mathrm{cal}}$ is the *calibrated* branch-aware posterior.

## 4. Sufficiency vector

$\mathbf S(B)=(S_1,\dots,S_9)$ with pass/fail and numeric margin per component:

| # | Component | Definition | Failure consequence |
|---|-----------|-----------|--------------------|
| $S_1$ | Effective independent evidence | $n_{\mathrm{eff}}\ge n_{\min}(\text{risk})$ | REQUEST independent evidence |
| $S_2$ | Independent source clusters | $\lvert\mathcal C\rvert\ge m_{\min}(\text{risk})$ | REQUEST |
| $S_3$ | Coverage | Required viewpoints/attributes/modalities covered for the task | REQUEST specific coverage |
| $S_4$ | Conflict mass | open decision-relevant conflict mass $\le\kappa_{\max}$ | REQUEST discriminating evidence / ESCALATE |
| $S_5$ | Dominance | No `SINGLE_CLUSTER_DOMINANCE` with uncertain trust | REQUEST corroboration |
| $S_6$ | Provenance completeness | Fraction of decision-relevant relations that are KNOWN/VERIFIED $\ge\varpi_{\min}$ | REQUEST provenance |
| $S_7$ | Relation sensitivity | $\varphi\le\varphi_{\max}$ | Tier escalation or REQUEST provenance |
| $S_8$ | Epistemic uncertainty / OOD | epistemic and OOD below limits | ESCALATE/ABSTAIN |
| $S_9$ | Identity | identity uncertainty low for identity-dependent decisions | REQUEST geometric views |

## 5. Decision gate

```mermaid
flowchart TB
  B["Belief B, calibrated posterior, sufficiency vector, utilities, risk profile"] --> C{"Confidence above tau_conf(risk)?"}
  C -- "no" --> NC["Compute VOI"]
  C -- "yes" --> S{"All required sufficiency components pass for this risk profile?"}
  S -- "yes" --> AC{"Action requires safety clearance?"}
  AC -- "yes" --> SAF{"Safety constraints satisfied?"}
  SAF -- "yes" --> ACT["ACT or ANSWER with evidence accounting"]
  SAF -- "no" --> ESC["ESCALATE"]
  AC -- "no" --> ACT
  S -- "no" --> NC
  NC --> V{"max VOI above 0 and channel available and budget remains?"}
  V -- "yes" --> REQ["REQUEST with plan"]
  V -- "no" --> H{"Stakes high or conflict persistent?"}
  H -- "yes" --> ESC
  H -- "no" --> ABS["ABSTAIN with reason code, or ANSWER with explicit insufficiency disclosure (low-risk profile only)"]
```

**Invariant:** `ACT` requires $\mathrm{Conf}\ge\tau_{\mathrm{conf}}$ *and* all required sufficiency components. `ANSWER` for low-risk profiles may be issued with failed sufficiency components only if the output carries the disclosure of which components failed.

## 6. Risk profiles and configurable thresholds

| Profile | Example | $\tau_{\mathrm{conf}}$ | $n_{\min}$ | $m_{\min}$ | $\kappa_{\max}$ | $\varpi_{\min}$ | $\varphi_{\max}$ | Allowed outputs |
|---------|---------|-----|-----|-----|-----|-----|-----|-----------------|
| LOW | Photo organisation | 0.7 | 1 | 1 | open allowed with disclosure | 0 | 0.3 | ANSWER, ABSTAIN |
| MEDIUM | Inventory identification | 0.9 | 2 | 2 | 0.5 mass | 0.3 | 0.15 | + REQUEST |
| HIGH | Inspection, triage | 0.97 | 3 | 3 | none open | 0.6 | 0.1 | + ESCALATE, gated ACT |
| CRITICAL | Safety-relevant action | 0.995 | 4 | 3 | none open | 0.8 | 0.05 | ACT only with human confirm |

These are **configuration defaults**, to be *set from calibration data and risk analysis per deployment* — not constants of the architecture. Threshold selection: **conformal risk control / Learn-then-Test** on a calibration split to bound the selective risk $\mathbb E[\text{loss}\mid\text{answered}]\le\alpha_{\mathrm{profile}}$ with confidence $1-\delta$ under exchangeability; reported as `UNVALIDATED_UNDER_SHIFT` otherwise.

## 7. Abstention reason codes
`INSUFFICIENT_EVIDENCE, UNRESOLVED_CONFLICT, UNKNOWN_PROVENANCE, OUT_OF_DISTRIBUTION, BUDGET_EXHAUSTED, RISK_THRESHOLD, IDENTITY_UNRESOLVED, NO_CHANNEL` — the reason is computed from *which sufficiency component failed* (a real computation), not text.

## 8. Escalation dossier
`ESCALATE` includes: the question, current beliefs with branches, the sufficiency failures, conflict records, top-$k$ evidence accounting, VOI results and why requests were not possible, and the trace id. Human feedback re-enters as **ledger evidence** with source `HUMAN` and its own provenance/trust.

## 9. Interfaces
* **In:** `B`, `CalibratedPosterior`, `SufficiencyVector`, `UtilitySpec`, `RiskProfile`, `Safety`, `ChannelSpec`.
* **Out:** `Decision{type, payload, confidence, sufficiency_report, evidence_accounting, reason_code?, trace_id}`.

## 10. Limitations
* Utility specifications are task-dependent human inputs; the system cannot infer correct stakes.
* Safety clearance is an external contract — RHAN only enforces what is specified.
