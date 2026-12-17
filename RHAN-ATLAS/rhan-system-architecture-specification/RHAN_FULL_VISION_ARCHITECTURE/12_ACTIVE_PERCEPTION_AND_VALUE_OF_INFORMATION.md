# 12 — Active Perception and Value of Information (VCC-A)

## 1. Principle

RHAN acquires information only when it is **expected to improve a decision more than it costs**. The target is not "reduce entropy" but "reduce *decision-relevant* uncertainty." The same objective governs computation (file 13).

## 2. Candidate actions

$\mathcal A_{\mathrm{acq}}=\{a\}$:

| Action type | Parameters | Example |
|-------------|-----------|---------|
| `VIEW` | camera pose / chosen camera / frame in a pool | "Obtain view from azimuth +60°" |
| `REGION` | entity + region/crop + resolution | "Zoom into the label region at 448 px" |
| `MODALITY` | modality $m$ + sensor | "Acquire depth / audio" |
| `ASK_USER` | structured query | "Please provide a photo of the underside" |
| `PROVENANCE` | which metadata field | "Which camera/session produced image 3?" |
| `WAIT` | duration | "Observe again in 2 s" (dynamic) |
| `COMPUTE` | tier (see file 13) | "Run T2 relation sampling" |

## 3. Decision-theoretic objective

Let $B$ be the current belief, $\mathcal D$ the decision set (file 16), $u(d,y)$ utility. Define the **expected utility of the best decision under belief $B$**: $V(B)=\max_{d\in\mathcal D}\mathbb E_{y\sim B}\,u(d,y)$ (including ABSTAIN with its own utility). For an acquisition $a$ producing observation $o\sim p(o\mid B,a)$ and posterior $B'=\mathrm{Revise}(B,o)$:

$$
\boxed{\;\mathrm{VOI}(a)\;=\;\underbrace{\mathbb E_{o\sim p(o\mid B,a)}\big[V(B'_{o})\big]-V(B)}_{\text{expected decision improvement}}\;-\;\underbrace{C(a)}_{\text{acquisition cost}}\;-\;\underbrace{\lambda_{\mathrm{risk}}\,\mathcal R(a)}_{\text{observation risk}}\;}
$$

$$
C(a)=\sum_j c_j\,\mathbb E[\text{resource}_j(a)]\quad(\text{time, energy, bandwidth, money, user burden, latency to decision}),
$$
$\mathcal R(a)=\Pr[\text{harm}(a)]\cdot\text{severity}$ (collision, privacy intrusion, user annoyance, policy violation). **Hard constraints** (safety, privacy, permission) are *not* penalties; they remove actions from $\mathcal A_{\mathrm{acq}}$.

**Stopping rule:** act on $\arg\max_a\mathrm{VOI}(a)$ if $>0$; otherwise stop acquiring and decide. Since $V$ is convex in $B$, expected improvement $\ge0$ (before costs) for a *correctly modelled* observation distribution; costs make the rule non-trivial. For *misspecified* observation models VOI can be positive spuriously — hence the **model-validity safeguard** (§7).

## 4. Estimating VOI

```mermaid
flowchart TB
  B["Current belief B (branches, relation samples)"] --> S1["Sample truth y from posterior (N=32)"]
  S1 --> S2["Evidence simulator: sample log-evidence for candidate a given y, entity state, expected quality, expected relations to ledger"]
  S2 --> S3["Revise belief with simulated item (using actual ELA/BSM, including dependence)"]
  S3 --> S4["Compute V(B') per sample"]
  S4 --> S5["Average minus V(B), minus cost, minus risk"]
```

* **Evidence simulator** $\mathcal S_\theta(a,\mathbf s^k,y)$: a generative model *in evidence space* (not pixels) giving the distribution of log-evidence vectors $\tilde{\boldsymbol\ell}$ and reliability $(q,\iota)$ that would result from acquiring $a$. It is conditioned on the entity's predicted view-dependent appearance (from PWM viewpoint dynamics), the candidate's view geometry, and modality statistics. Trained on logged (action, resulting evidence) pairs: CO3D frame pools provide thousands of (pose → evidence) pairs per object.
* **Relation prediction for candidates:** expected acquisition relation to existing ledger items (same session ⇒ high $\rho$) is predicted from the acquisition context, so a "cheap extra frame from the same camera" is predicted to have low marginal value (high dependence) while an independent camera has higher value. This is the mechanism by which dependence modelling changes *what RHAN chooses to look at*.
* **Ledger-faithful revision:** simulated items go through the real ELA/BSM revision code path, so VOI inherits the dependence discount, conflict logic and cap on single-cluster dominance.
* **Myopic vs. non-myopic:** one-step VOI at T1; two-step lookahead (beam width 4) at T2 for sequences of views; for embodied settings, an amortised policy handles longer horizons.

## 5. Which uncertainty matters (information targeting)

Questions $\mathcal Q$ (file 08) are scored by **decision relevance** $\mathrm{DR}(q)=V(B^{\mathrm{resolve}\,q})-V(B)$, with $B^{\mathrm{resolve}\,q}$ obtained by conditioning on each possible answer to $q$ weighted by posterior. Acquisition candidates are generated *for the highest-DR questions*, and uncertainty types map to action families:

| Dominant uncertainty | Preferred actions |
|---------------------|-------------------|
| Identity/state | `VIEW` with large baseline (geometric discrimination), `REGION` on distinguishing parts |
| Relation/provenance | `PROVENANCE`, or `VIEW` from an *independent* source |
| Epistemic | `ASK_USER`, escalate to human, additional labelled supervision |
| Aleatoric (genuine ambiguity) | Different modality/viewpoint that changes the information structure; otherwise abstain |
| Conflict | Discriminating observation maximising expected $\kappa$ reduction between coalitions |
| Predictive | `WAIT`/observe sooner |

## 6. Where to look: viewpoint, region, modality

* **Viewpoint:** candidate poses sampled on the viewing sphere around the entity (azimuth/elevation grid, 24 × 3 bins matching appearance memory), restricted to reachable/available ones; or from a finite pool (retrieval mode). VOI computed per candidate with simulated evidence.
* **Region:** candidate regions from slot masks and part proposals; the simulator predicts evidence at higher resolution for each; the region is chosen by VOI per compute cost.
* **Modality:** simulator per modality; cost differs; choose by VOI. Cross-modal acquisitions are favoured when the dominant uncertainty is not reducible by the present modality (aleatoric under vision).

## 7. Safeguards

1. **Model-validity safeguard:** evidence-simulator calibration is monitored by comparing *predicted* vs *realised* information gain; if the ratio drifts outside $[0.5,2]$, VOI is capped by a conservative multiplier and the policy falls back to uncertainty-driven heuristics flagged as such.
2. **Selection-bias safeguard:** requested observations are marked `acquisition_context=RHAN_REQUESTED`; calibration and evaluation are done under the acquisition policy (adaptive-stopping bias).
3. **Budget:** a global acquisition budget $\mathcal B_{\mathrm{acq}}$ per episode; Lagrangian price $\mu$ enforced.
4. **Non-redundancy:** VOI explicitly accounts for dependence; repeated requests of the same type are penalised by falling VOI.
5. **User interaction etiquette:** `ASK_USER` limited to $n_{\max}$ requests per episode; each request carries a specific, answerable query and a stated reason from the trace.

## 8. Amortised policy

A policy network $\pi_\varphi(a\mid B)$ reads a *compact summary* of $B$ (not raw tokens): per-question uncertainty decomposition, DR scores, relation sensitivity, ledger coverage map (viewpoint bins, modalities), budget state, mode. Trained by **distillation of Monte-Carlo VOI**:

$$
\mathcal L_{\mathrm{VOI}}=\mathrm{KL}\Big(\mathrm{softmax}\big(\mathrm{VOI}^{\mathrm{MC}}(\cdot)/T\big)\ \Big\|\ \pi_\varphi(\cdot\mid B)\Big)+\lambda\,\big(\hat v_\varphi(a,B)-\mathrm{VOI}^{\mathrm{MC}}(a)\big)^2,
$$
plus a stop head trained on $\mathbf 1[\max_a\mathrm{VOI}^{\mathrm{MC}}\le0]$. At runtime MC-VOI is used when compute tier ≥ T2 or when the amortised value head is uncertain (ensemble disagreement); otherwise the policy is used directly. RL fine-tuning in a simulator (optional, Milestone E+) may refine $\pi_\varphi$ *under the same reward as VOI* and with MC-VOI as a regulariser (prevents drift from decision-theoretic behaviour).

## 9. Interaction modes

| Counterpart | Acquisition interface | Specifics |
|-------------|----------------------|-----------|
| **User supplying another image** | `ASK_USER{target_entity, requested_view_description, reason_ref, urgency}` | Natural-language rendering generated from the structured request *and* the trace (explanation refers to the real question and conflict ids) |
| **Movable camera** | `MOVE{pose_target, speed}` | Reachability + collision constraints hard; PWM predicts view change |
| **Multi-camera system** | `SELECT_CAMERA{ids}` | Camera independence prior from provenance memory; selects *independent* cameras |
| **Simulated environment** | `ENV_ACTION{...}` through an environment adapter | Gives full MC-VOI validation with ground truth |
| **Sensor-equipped platform** | `SENSOR_TASK{sensor, params}` | Energy and latency costs; hard safety envelope |

## 10. Passive operation
When no acquisition channel exists (`channels=∅`), VCC reduces to computing the *information that would help* as a **recommendation** in the output ("this decision would benefit from X"), and acts only via compute (file 13), ANSWER, ABSTAIN, ESCALATE.

## 11. Interfaces
* **In:** `B`, `Questions`, `UtilitySpec`, `ChannelSpec`, `Budget`.
* **Out:** `AcquisitionPlan{action, voi, voi_components{gain, cost, risk}, target_question, simulator_version}` or `STOP{reason}`.

## 12. Limitations
* The value of VOI is only as good as the evidence simulator; initial simulator is trained on CO3D frame pools and applies only to that kind of view distribution.
* Non-myopic planning beyond two steps is not part of the validated scope.
