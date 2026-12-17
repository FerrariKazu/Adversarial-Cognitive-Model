# 11 — Predictive World Model (PWM)

## 1. Decision

PWM is an **entity-centric latent dynamics model (Recurrent State-Space Model per entity with sparse relational message passing)** that predicts *changes to the internal scene representation* — entity states, relations, events — in **latent slot space**, never in pixel space, and that is updated by the same observations that drive the belief state.

Rejected: next-frame video prediction (disconnected from entities and beliefs), monolithic scene latent (no object persistence), deterministic dynamics (no uncertainty).

## 2. State

For each entity $k$: $\mathbf s_t^k=(\mathbf h_t^k,\mathbf z_t^k)$ with deterministic memory $\mathbf h\in\mathbb R^{256}$ and stochastic latent $\mathbf z\in\mathbb R^{64}$ (diagonal Gaussian). Scene state: $\mathcal W_t=\big(\{\mathbf s_t^k\},\ \mathcal G_t,\ \text{camera/context state}\ \mathbf c_t\big)$.

Each state *cell* (any decodable quantity: pose, attribute, relation, existence) carries an **epistemic tag** $\in\{\text{OBSERVED},\text{INFERRED},\text{PREDICTED},\text{HYPOTHETICAL}\}$:

| Tag | Condition |
|-----|-----------|
| OBSERVED | Directly attributed to an observation at the current epoch with association weight above threshold |
| INFERRED | Posterior over a quantity not directly observed now, obtained by filtering past observations (e.g., occluded but tracked) |
| PREDICTED | Obtained by transition with no corrective observation for that cell |
| HYPOTHETICAL | Under an intervention or counterfactual (file 14) |

Tags are *deterministic functions of the computation history*, not predicted by a network.

## 3. Transition model (prior)

$$
\mathbf m_t^k=\sum_{l\in\mathcal N(k)}w_{kl}\,\phi_{\mathrm{msg}}\big(\mathbf s_{t-1}^k,\mathbf s_{t-1}^l,\mathbf e_{kl}\big),\qquad
\mathbf h_t^k=\mathrm{GRU}\big(\mathbf h_{t-1}^k,\,[\mathbf z_{t-1}^k,\ \mathbf a_t,\ \mathbf m_t^k,\ \Delta t]\big),
$$
$$
p_\theta(\mathbf z_t^k\mid\mathbf h_t^k)=\mathcal N\big(\boldsymbol\mu_\theta(\mathbf h_t^k),\mathrm{diag}\,\boldsymbol\sigma^2_\theta(\mathbf h_t^k)\big).
$$

* $\mathcal N(k)$: sparse neighbours (k-NN in predicted 3D position, $k\le6$, plus entities linked by scene-graph edges with $\beta>0.3$); $\mathbf e_{kl}$: geometric relation features; $w_{kl}$ gate from edge existence belief (a *belief*, so uncertain relations contribute proportionally).
* $\mathbf a_t$: action/context (camera motion, platform command, intervention flags); $\Delta t$ the time gap (continuous-time via learned decay for gaps).
* **Static-class shortcut:** if the dynamics classifier gives $\Pr[\text{static}]>0.95$, the transition is the identity on semantic components plus small process noise $\sigma^2_{\mathrm{proc}}$ — guaranteeing exchangeable evidence integration (file 08 §6).
* **Dynamics classifier** $\varpi^k=\Pr[\text{entity }k\text{ static}]$: binary calibrated head on $\mathbf h$.

## 4. Observation model

For observation $i$ associated to entity $k$ (weights $a_{ik}$):

$$
p_\theta(\mathbf u_{ik}\mid\mathbf s_t^k,\mathrm{cam}_i)=\mathcal N\big(\mathrm{Dec}_{m_i}(\mathbf s_t^k,\mathrm{cam}_i),\ \mathbf R_{ik}\big)
$$

where $\mathbf u_{ik}$ is the *slot summary* (appearance feature, 2D/3D box, pose, visibility) from EAE, and $\mathrm{Dec}_m$ a modality-specific decoder to slot-summary space. The **observation covariance is reliability-scaled**:

$$
\mathbf R_{ik}=\mathbf R_{0,m}\Big/\big(\pi_{i}(\mathsf R)+\varepsilon\big)\,\cdot\,\frac{1}{v_{ik}}\cdot\frac{1}{a_{ik}},
$$

so low-trust, low-visibility, poorly-associated observations have small influence on the state (analogous to a Kalman gain), and **verified-untrusted** items have infinite covariance (zero gain), consistent with the ledger gate.

## 5. Filtering (posterior)

$$
q_\phi(\mathbf z_t^k\mid\mathbf h_t^k,\{\mathbf u_{ik}\})=\mathcal N\big(\boldsymbol\mu_q,\boldsymbol\sigma_q^2\big),\quad \text{with precision}\ \Lambda_q=\Lambda_{\mathrm{prior}}+\sum_i J_i^\top\mathbf R_{ik}^{-1}J_i\ (\text{learned approximate update}).
$$

The learned encoder produces $\boldsymbol\mu_q$; the **precision-additive structure is imposed** so that the information from independent observations adds and dependent ones (through cluster factors from ERP) are discounted by $1/(1+(n_c-1)\rho_c)$ in the same way as in ELA. Thus the state filter and the belief aggregator share the same dependence logic.

Result: the filtered state $\mathcal W_{t|t}$ that BSM reads and writes; BSM's semantic posteriors can feed back as a **semantic correction** to $\mathbf z$ through a small bounded projection (only for propositions with status SUPPORTED).

## 6. Prediction horizon and uncertainty propagation

* **Horizons:** $H\in\{1,2,4,8\}$ steps at T1 (only $H=1$ routinely), up to 32 at T3.
* **Particles:** $M=8$ rollouts at T2 (32 at T3) from $\mathbf z_t\sim q_\phi$ through the transition; each step samples $\mathbf z\sim p_\theta$.
* **Epistemic dynamics uncertainty:** an ensemble of 3 transition heads (shared encoder); the predictive distribution is the mixture over members × particles.
* **Calibration:** per-horizon conformal calibration of predictive intervals on held-out sequences; the system exposes the *empirical coverage per horizon*.
* **Uncertainty growth:** monitored — predicted variance must be non-decreasing in $H$ in absence of observations (soft constraint) and exceeds the observed error with calibrated probability.

## 7. What is observed vs. predicted (anti-circularity rules)

1. **Predictions never enter the evidence ledger.** Predicted observations are stored in a separate **prediction log** with ids; only real observations create evidence items.
2. **No predicted-evidence reuse:** ELA's prior uses the *predicted state* but the *evidence head* receives the predicted state only as context; predicted features are never input as a token set.
3. **Self-consistency guard:** if an update step's posterior has information entirely attributable to prior (no new evidence), its status is PREDICTED, not INFERRED.
4. Every prediction record: `{prediction_id, made_at, target_time, entity, cell, distribution, horizon, model_version}`; resolved when an observation arrives and scored.

## 8. Prediction error, surprise and revision

Surprise at epoch $t$: $\varsigma_t=-\log p_\theta(\mathbf u_t\mid\text{prior})$, normalised via PIT/quantile calibration to a per-entity z-score $\tilde\varsigma_t$.

```mermaid
flowchart LR
  P["Prior prediction (PREDICTED cells)"] --> C["Compare with observation"]
  O["Observation (reliability-scaled)"] --> C
  C --> S{"Calibrated surprise above threshold?"}
  S -- "no" --> U["Normal filter update"]
  S -- "yes" --> A1["Re-check reliability of observation (maybe source error)"]
  A1 --> A2["Re-check association (maybe different entity)"]
  A2 --> A3["Change-point hypothesis: inflate process noise, new branch"]
  A3 --> A4["Open conflict candidate with explanation E_dyn"]
  A4 --> A5["Escalate compute tier, add question"]
  U --> N["Posterior state"]
  A5 --> N
```

The order matters: RHAN first asks *whether the observation is wrong* (reliability), then *whether it is about a different entity* (association), and only then *whether the world changed*. These correspond to the explanation set in file 10 and are scored against each other by marginal likelihood, not applied by fixed priority (the order is the default evaluation order, not a decision).

## 9. Events

Events are **typed change-point propositions** with temporal extent: `APPEAR, DISAPPEAR, MOVE_START, MOVE_STOP, CONTACT, SEPARATE, STATE_CHANGE, OCCLUDED, REAPPEAR`. Detected by event heads on $(\mathbf s_{t-1},\mathbf s_t,\varsigma_t)$, represented as propositions in $\Pi$ with ledger links to the observations that triggered them. Events are *beliefs*, can be revised, and are the basis for question answering about "what happened."

## 10. Interaction with perception and belief

```mermaid
flowchart TB
  EAE["Entity association (uses predicted state for queries and geometry)"] --> PWM
  PWM["PWM transition and filter"] --> BSM["Belief state (prior and surprise)"]
  BSM --> PWM
  ERP["Relations / reliability"] --> PWM
  PWM --> VCC["VCC: predicted evidence for VOI"]
  PWM --> CF["Counterfactual engine"]
  OBS["Observations"] --> EAE
```

PWM provides: (i) priors for association and for ELA, (ii) surprise, (iii) event beliefs, (iv) simulation substrate for VOI (predict what a candidate observation would look like in slot-summary space) and for counterfactuals. PWM receives: (i) reliability-scaled observations, (ii) association weights, (iii) semantic corrections, (iv) actions.

## 11. What the world model is trained on (honesty about CO3D)

* **CO3D:** static objects with a moving camera. It supports learning **viewpoint dynamics** (how an entity's slot summary and evidence change with camera pose; the "action" is camera motion). It **cannot** teach object motion dynamics, interactions, or events.
* Therefore Milestone D delivers: (a) viewpoint-conditioned entity prediction (validated on CO3D), (b) the full dynamic transition and event machinery, trained and validated on **simulated** dynamic scenes with known physics and on any approved dynamic video data. Acquisition of dynamic datasets: `REQUIRES_AUTHORISATION`.
* No claim of real-world object-dynamics prediction is made until dynamic real data are used.

## 12. Interfaces

* **In:** `WorldState(t-1|t-1)`, `Action`, `ObservationSummaries`, `AssociationWeights`, `ReliabilityScalings`.
* **Out:** `WorldState(t|t)`, `WorldState(t+h|t)` distributions (tagged), `Surprise`, `EventBeliefs`, `DynamicsClass`, `PredictionLog` entries.

## 13. Limitations

* Latent dynamics are not physically interpretable by themselves; interpretable quantities exist only through decoders with supervision.
* Interaction modelling is sparse; dense crowds exceed design.
* Long-horizon uncertainty is dominated by learned variance whose calibration decays with $H$.
