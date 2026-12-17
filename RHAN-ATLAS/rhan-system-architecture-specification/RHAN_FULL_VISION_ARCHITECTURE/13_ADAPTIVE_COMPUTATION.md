# 13 — Adaptive Computation Allocation (VCC-C)

## 1. Principle

Computation is an *action with a cost* and an *expected benefit* in decision quality. RHAN spends it where expected net benefit is highest, under resource budgets, with a set of **mandatory, non-skippable operations**.

## 2. Mandatory vs. adaptive operations

| Always executed (cheap, safety/audit critical) | Adaptive (controller decides) |
|-----------------------------------------------|-------------------------------|
| Input validation | Encoder execution (full / cached / high-res crops) |
| Content hash and canonicalisation | Entity-association depth |
| Duplicate check | Relation sampling count $S$, forensic features, higher-order relations |
| Provenance recording, trace write | Information-head evaluation |
| Verified-untrusted gate check | World-model rollouts $M$, horizon $H$ |
| Retraction processing | Counterfactual queries |
| Final decision gate | MC-VOI vs. amortised policy |

## 3. Compute tiers (recap) and cost model

| Tier | Operations | Relative cost (FLOPs, ViT-S baseline = 1 for one T1 encode) | Latency target (single GPU / CPU-ledger) |
|------|-----------|------------------------------------------------------------|------------------------------------------|
| T0 | Ledger-only, cached tokens | 0.001 | < 5 ms (CPU) |
| T1 | Encode, associate, relations $S=16$, evidence, revise | 1.0 | < 80 ms |
| T2 | + 448 px crops, $S=64$, higher-order relations, MC-VOI, deeper association | 5–8 | < 500 ms |
| T3 | + PWM rollouts $M=32$, counterfactuals, two-step VOI | 15–25 | < 3 s |

Costs are *measured*, stored per component in the **cost table** (file 23) and updated online; the controller uses measured costs, not nominal ones.

## 4. Allocation objective

For each decision epoch choose a compute plan $\kappa=(\kappa_{\mathrm{enc}},\kappa_{\mathrm{assoc}},\kappa_{\mathrm{rel}},\kappa_{\mathrm{pwm}},\ldots)$ (a tier per component) to maximise

$$
J(\kappa)=\underbrace{w(B)\,\mathbb E\big[\Delta V\mid\kappa\big]}_{\text{decision-importance-weighted improvement}}-\mu\cdot\mathrm{cost}(\kappa)\quad\text{s.t.}\ \mathrm{cost}(\kappa)\le\mathcal B_t,
$$

* $w(B)$: **decision importance**, increasing in the stakes (risk profile, severity of the most costly error) and in the proximity of the decision to its threshold.
* $\mathbb E[\Delta V\mid\kappa]$: expected improvement in $V$ attributable to the extra computation (e.g., better relation sampling reduces relation-sensitivity; higher resolution resolves ambiguity). Estimated by a **gain predictor** $\hat g_\phi(B,\kappa)$ trained from logged runs (§6).
* $\mu$: price of computation (Lagrange multiplier), updated online by dual ascent to meet the average budget: $\mu\leftarrow[\mu+\eta(\overline{\mathrm{cost}}-\mathcal B)]_+$.
* $\mathcal B_t$: hard per-epoch budget (latency/FLOPs/energy).

## 5. Triggers and component-specific allocation

| Condition (from $B$) | Escalation |
|----------------------|-----------|
| New observation is exact duplicate | T0 (nothing changes; multiplicity recorded) |
| Margin high, $\varphi$ (relation sensitivity) low, no conflict, stakes low | **Early stop at T1** |
| High aleatoric/epistemic uncertainty with ambiguous region | Higher-resolution crop inspection of the region maximising predicted informativeness |
| Identity uncertainty (association max < 0.8) | Deeper association: more Sinkhorn iterations, geometry re-check, appearance memory comparison across viewpoint bins |
| Conflict open | Detailed relational reasoning: $S=64$, forensic features, strength head, explanation weights |
| High decision importance and dynamic entity | PWM rollouts, extended horizon, surprise analysis |
| Budget low | Degrade gracefully to cheaper tier; flag `BUDGET_LIMITED` in trace; sufficiency penalised if the skipped computation was predicted valuable |

## 6. Policy and training

* **Controller $\pi_\kappa(B,\mathcal B_t,w)$:** a small MLP (≈100k parameters) over the belief summary; outputs a tier per component.
* **Training by distillation of an oracle:** for logged episodes, run all tiers; the *oracle tier* is the cheapest tier whose decision and calibrated posterior match T3 within tolerance: $\mathrm{KL}(\bar p_{T3}\|\bar p_\kappa)\le\epsilon_{\mathrm{KL}}$ and the same decision. The controller is trained with a cost-weighted cross-entropy to predict the oracle tier, plus a safety asymmetry: *under-allocation errors are penalised more* than over-allocation.
* **Gain predictor** $\hat g_\phi$: regression of realised $\Delta V$ and KL change between tiers.
* **Safety rule:** if controller's confidence is low (ensemble disagreement), choose the next higher tier.

## 7. Stopping and anytime behaviour

All subsystems are **anytime**: ELA/BSM provide a valid posterior at each tier; higher tiers refine rather than replace. A **stopping certificate** is recorded: at stop time the (margin lower bound under relation samples, conflict status, VOI ≤ cost, budget state). If stopping was due to budget rather than sufficiency, the certificate says `BUDGET_STOP`, and DAG applies stricter thresholds.

```mermaid
flowchart LR
  S["Start epoch at T0 or T1"] --> E{"Stop criteria met?"}
  E -- "yes" --> CERT["Write stopping certificate"] --> DEC["Decision gate"]
  E -- "no" --> G["Predict gain of next tier"]
  G --> C{"Gain times importance above price times cost and within budget?"}
  C -- "yes" --> UP["Escalate selected components"] --> E
  C -- "no" --> CERT
```

## 8. Streaming allocation
* **Keyframe gating:** in video, a lightweight change detector (token-space distance to previous keyframe, PWM predicted-vs-observed residual) decides whether to run full encoding (T1) or propagate by T0 prediction; surprise forces T1+.
* **Asynchronous queues:** encoding runs on GPU in a separate worker; the ledger/belief runs on CPU; backpressure drops *optional* work (tier escalations) before mandatory work.
* **Predictable latency:** deadlines map to budget $\mathcal B_t$.

## 9. Interfaces
* **In:** `B` summary, `Budget{flops,latency,energy}`, `RiskProfile`, `CostTable`.
* **Out:** `ComputePlan{tier_per_component, expected_gain, price_mu, reason_codes}`, `StoppingCertificate`.

## 10. Limitations
* The gain predictor can mis-estimate for unfamiliar situations; safety rule (escalate when uncertain) trades cost for safety.
* Measured cost tables are hardware-specific.
