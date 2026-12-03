# RHAN Architecture Amendment 1.1  
## Concrete inference, likelihood, visual evidence, adaptive control, and causal implementation

Agreed. The previous dossier specified a factor-graph representation but did not commit to a solver. It also left important links between association, likelihood factors, runtime computation, and causal reasoning under-specified.

This amendment resolves the six requested deliverables. It **supersedes the corresponding inference, model, training, visual-perception, runtime, milestone, and validation sections** of the previous dossier. It is an architecture specification; it does not claim that the specified components are implemented or experimentally demonstrated.

## Decisions made

| Deliverable | Committed decision |
|---|---|
| Inference algorithm | **Fixed-lag Rao–Blackwellized multi-hypothesis particle filter (FL-RBPF)**, with discrete association hypotheses, conditional square-root UKFs, and a fixed-lag particle smoother |
| Association and history | Association is an explicit latent variable in the joint model; survival, birth, detection, clutter, and missed-detection processes are defined. Runtime maintains a bounded filtering state and fixed-lag smoother, not an unbounded posterior graph |
| Factor learning | Add an explicit **joint factor-likelihood objective**. Remove the undefined complementarity loss. Train active sensing and adaptive computation as separate decision problems |
| Initial visual evidence | Define a versioned proposition ontology and a typed image-to-factor pipeline; an observation produces calibrated likelihoods or measurement distributions, not generic confidence weights |
| Adaptive computation | Add a bounded control loop that compares the value of processing already-acquired evidence with the value of acquiring new evidence |
| Causal reasoning | Add a structural-causal-model registry, a counterfactual inference procedure, a dedicated implementation milestone, and causal validation gates |

---

# 1. Committed inference algorithm

## 1.1 Solver selection

The operational RHAN solver is a **fixed-lag Rao–Blackwellized multi-hypothesis particle filter**:

> **FL-RBPF = particles over discrete world and identity hypotheses + a square-root unscented Kalman filter (UKF) for continuous geometry and motion + fixed-lag particle smoothing.**

The factor graph describes the probability model. **It is not itself the solver.** RHAN does not use loopy belief propagation or generic variational inference as its runtime inference engine.

The solver makes these approximations explicit:

- A particle represents one discrete world-structure hypothesis: entity births, deaths, associations, identity alternatives, and discrete relation or motion modes.
- Conditional on a particle, each entity’s continuous geometry and motion state is represented by **one Gaussian**, updated with a square-root UKF.
- Conditional on a particle, finite categorical properties such as class and color are retained as categorical distributions and updated by likelihood multiplication.
- The mixture of particles represents multimodality across structural and identity hypotheses.
- The live smoothing graph has a fixed lag. Older inference is retained as a bounded posterior summary plus archived provenance, not as a growing live graph.

This is the selected algorithm for the complete architecture. The defaults below define the **first operational profile**; larger deployments may increase its budgets without changing its semantics.

## 1.2 Initial operational state and continuous update

For the first RGB-only, fixed-camera profile, an entity’s continuous state is:

\[
x_{e,t} =
[u,v,\log w,\log h,\dot u,\dot v,\dot{\log w},\dot{\log h}]^\top,
\]

where \(u,v,w,h\) are normalized image coordinates and box dimensions. The motion transition is constant velocity:

\[
x_{t+\Delta}^{-}=F(\Delta)x_t,\qquad
P_{t+\Delta}^{-}=F(\Delta)P_tF(\Delta)^\top+Q(\Delta),
\]

with the constant-velocity block

\[
F(\Delta)=
\begin{bmatrix}
I_4 & \Delta I_4\\
0 & I_4
\end{bmatrix}
\]

under the position/velocity ordering, and a calibrated process-noise matrix \(Q(\Delta)\). This first profile does not claim metric 3D position.

When calibrated camera geometry and depth or sufficient multi-view geometry are available, RHAN uses a world-frame position and velocity state in the same inference engine. Without those inputs, it retains image-relative geometry and does **not** present it as a 3D world position.

Each particle contains one square-root UKF Gaussian per active entity. For an observation measurement \(z\), the UKF produces an innovation mean \(\hat z\), innovation covariance \(S\), and cross-covariance \(C\), then updates:

\[
K=CS^{-1},\qquad
\mu^+=\mu^-+K(z-\hat z),\qquad
P^+=P^- - KSK^\top.
\]

The square-root implementation maintains numerical stability. Nonlinear camera projection and measurement functions use the unscented transform. Correlated measurements from a shared acquisition group are stacked and updated jointly; they are **not** applied as independent Kalman measurements.

## 1.3 Complete joint probability model

Let:

- \(X_t\): the set of entity states at time \(t\), including existence, category, attributes, geometry, motion, and entity lineage.
- \(A_t\): assignment variables mapping detections to existing entities, births, or clutter.
- \(D_t\): detection measurements, including localization, masks, and association measurements.
- \(Z_g\): proposition-specific measurements for evidence group \(g\).
- \(R_g\): the relation/dependence type for group \(g\).
- \(U_g\): a possible shared source effect.
- \(M\): sensor, time, provenance, and acquisition metadata.
- \(a_t\): an action or control input.

The joint model is:

\[
\begin{aligned}
&p(X_{0:T},A_{1:T},D_{1:T},Z_{1:G},R_{1:G},U_{1:G}\mid M,a)\\
&=
p(X_0)
\prod_{t=1}^{T}
p_{\mathrm{dyn/birth}}(X_t\mid X_{t-1},a_{t-1})
\prod_{g=1}^{G}
p(R_g\mid M_g)\,
p(U_g\mid R_g,M_g)\,
\Psi_{\theta,g}
\left(
D_g,A_g,Z_g
\mid
X_{\operatorname{scope}(g)},R_g,U_g,M_g
\right).
\end{aligned}
\]

\(\Psi_{\theta,g}\) is a **joint observation and association likelihood** for that group. It covers detection, localization, assignment, and proposition measurements without counting the same observation twice. Where a group has no shared source cause, its likelihood may factor into conditionally independent terms. Where observations may share errors, a joint factor is used.

If a group model uses overlapping measurement features for identity and category, it must represent their joint or conditional distribution. It may not multiply separately trained factors as if the features were independent.

### Survival, birth, death, and persistence

For every active entity \(e\):

- It survives with probability \(p_S(e)\).
- If it survives, its continuous state follows the transition model and its identity lineage persists.
- If it dies, it leaves the active state but its historical identity may remain in episodic memory for possible later re-identification.
- New entities enter through a Poisson birth process with intensity \(\lambda_B(x,c)\), or its finite Bernoulli equivalent in a constrained deployment.

A missed detection does not itself mean death. It affects existence through the observation model and the predicted visibility and detection probability.

### Detection, clutter, and assignment

For each sensor exposure, each active entity generates a detection with probability:

\[
p_D(e,s)=p_D(\text{visibility},\text{quality},\text{sensor},e).
\]

If detected, its measurement is drawn from the sensor observation model. False detections are generated by a sensor-specific clutter process with intensity \(\kappa_s(d)\). A birth candidate has a detection likelihood induced by \(\lambda_B\) and the sensor model.

For a detection \(d_j\), candidate assignment weights include:

\[
\begin{aligned}
\tilde w_{j,e} &=
r_e^-\,p_D(e,s_j)\,g_D(d_j\mid x_e^-,s_j),\\
\tilde w_{j,\mathrm{birth}} &=
\int \lambda_B(x,c)\,p_D(c,s_j)\,
g_D(d_j\mid x,c,s_j)\,dx\,dc,\\
\tilde w_{j,\mathrm{clutter}} &= \kappa_{s_j}(d_j),
\end{aligned}
\]

where \(r_e^-\) is predicted existence after survival and before the current detection update. For a complete assignment \(A\),

\[
\pi(A\mid D,X^-,M)
\propto
\mathbf 1_{\mathrm{valid}}(A)
\left[\prod_{j:a_j=e}\tilde w_{j,e}\right]
\left[\prod_{j:a_j=\mathrm{birth}}\tilde w_{j,\mathrm{birth}}\right]
\left[\prod_{j:a_j=\mathrm{clutter}}\tilde w_{j,\mathrm{clutter}}\right]
\left[\prod_{e:\,\mathrm{visible,\ missed}}(1-r_e^-p_D(e,s))\right].
\]

This is normalized over **valid global assignments**, not by independently normalizing each detection. The survival and birth processes define the temporal prior; the detection and clutter model defines how associations are generated and updated by observations.

Hard assignment constraints are:

- A detection cannot be assigned to more than one entity.
- Within one sensor exposure, a track cannot receive multiple detections after verified duplicate and detector-overlap handling.
- The same entity may receive detections from different cameras in the same synchronized epoch.
- An assignment to a dead entity is forbidden unless represented as an explicit, low-prior re-identification hypothesis.
- If an association is not resolved, it remains a distribution over candidate entities, birth, and clutter.

### Dependence groups

For a calibrated relation model, RHAN marginalizes a finite relation variable:

\[
\phi_g(s)
=
\sum_r p(r\mid M_g)
\int p(u\mid r,M_g)\,
p_\theta(Z_g\mid s,A_g,r,u,D_g,M_g)\,du.
\]

A direct group likelihood may already have marginalized the shared effect \(U_g\). That is the first implementation for known acquisition groups. If \(p(r\mid M_g)\) is not calibrated, RHAN does **not** invent it: it reports sensitivity over the supported relation models or keeps the relationship unresolved.

An exact duplicate is canonicalized before factor construction. A near duplicate is not treated as an exact duplicate.

## 1.4 Particle representation and updates

The posterior approximation at runtime is:

\[
\hat p(X_t,A_{1:t},C_t\mid D_{1:t},Z_{1:G})
=
\sum_{k=1}^{N} w_t^{(k)}
\,\delta_{d_t^{(k)}}\,
\prod_e
\mathcal N(x_{e,t};\mu_{e,t}^{(k)},P_{e,t}^{(k)})
\prod_e \operatorname{Cat}(c_e;q_{e,t}^{(k)}),
\]

where \(d_t^{(k)}\) contains the discrete track topology, assignment, survival/birth, and discrete relation hypotheses. The class distribution \(q_e^{(k)}\) is Rao–Blackwellized within a particle rather than sampled as a point class.

For a categorical likelihood factor \(\phi_g(c)\), each particle updates:

\[
Z_g^{(k)}=\sum_c q_e^{(k)}(c)\phi_g(c),\qquad
w^{(k)}\leftarrow w^{(k)} Z_g^{(k)},\qquad
q_e^{(k)}(c)\leftarrow
\frac{q_e^{(k)}(c)\phi_g(c)}{Z_g^{(k)}}.
\]

This both updates the property belief and reweights the particle’s identity hypothesis. A factor with neutral likelihood leaves the state unchanged.

For continuous measurements, the UKF innovation likelihood updates particle weight, and the conditional Gaussian is updated with the UKF. A shared-source group supplies a joint likelihood and joint measurement covariance rather than a product of marginal likelihoods.

### Assignment search, resampling, and runtime defaults

The first operational profile is:

- \(N=512\) global particles.
- Up to 16 valid global assignment descendants per parent particle in one observation epoch.
- A total best-first assignment-search cap of 65,536 expanded nodes per epoch.
- Gating by predicted measurement covariance, with birth and clutter alternatives retained.
- Systematic resampling when effective sample size falls below \(N/2=256\), or when a larger branch population must be reduced to the configured particle budget.
- Two local Metropolis–Hastings reassignment/re-identification rejuvenation sweeps after resampling, using the complete fixed-lag target density.
- One UKF update per joint measurement group; no unspecified iterative graph solver.

The best-first assignment search uses canonical observation ordering and a fixed tie-break rule. It stops when all relevant assignments are enumerated, when the remaining posterior-mass bound is below 1%, or when the node cap is reached. If the search stops at the cap without a useful tail-mass bound, the belief snapshot is marked **incomplete**. RHAN must not present an incomplete approximation as a fully resolved posterior.

Particles with identical discrete states and identical association histories may be coalesced by summing weights. The system does not merge particles with different identity or association hypotheses merely because their embeddings look similar.

The normalized particle weights provide:

\[
\operatorname{ESS}=\frac{1}{\sum_k (w^{(k)})^2}.
\]

RHAN records ESS, unique discrete hypotheses, assignment-search coverage, resampling events, and numerical status. An SMC update does not have a generic iterative-convergence claim. Its termination conditions are the finite search and resource conditions above.

## 1.5 Bounded historical inference

RHAN does **not** retain an in-memory posterior over every state \(S_{0:t}\). It maintains:

1. The current filtering posterior.
2. A fixed-lag smoothed history for the most recent 30 synchronized epochs, capped at 2 seconds.
3. A bounded boundary summary for continuing entities.
4. An external, versioned evidence and provenance ledger.

Within the lag, discrete trajectories are smoothed by backward simulation over particle ancestry. Conditional continuous trajectories use a square-root unscented RTS smoother. When the lag advances, old states are marginalized. Their effects survive in particle weights, current Gaussian state summaries, categorical posterior summaries, and references to the archived factors that created those updates.

Full provenance records remain in the ledger but are not repeatedly multiplied into the live belief. If a factor is later invalidated, RHAN can replay the affected entity or episode from a checkpoint and its archived factors. A factor group that is still open retains a compact group summary; if its dependence cannot be summarized or its group model is out of scope, the system reports unresolved dependence rather than silently treating it as independent.

The runtime must describe its output as a **filtering posterior with a fixed-lag smoothed window**, not as an exact posterior over all historical world states.

---

# 2. Initial visual evidence ontology and image-to-factor transformation

## 2.1 Initial proposition vocabulary

The initial RGB ontology is versioned as `visual-ontology-v1`:

| Proposition or measurement | Scope and meaning |
|---|---|
| `entity_present(e,t)` | Whether an entity exists in the observable region/time; a non-detection is informative only through a valid detection/visibility model |
| `category(e,t)` | A task-configured category set plus `unknown/other`; it is not an open-world identity guarantee |
| `color_family(e,t)` | Coarse color family, only when enough relevant pixels are visible and lighting uncertainty is modeled |
| `visibility(e,t)` | Visible, partially occluded, occluded, or outside the sensor’s field of view |
| `image_geometry(e,t)` | Bounding box and mask measurements with distributions, not point certainties |
| `image_motion(e,t)` | Image-plane position, scale, and motion state; metric motion is not inferred without suitable geometry |
| `same_entity(i,j)` | A probabilistic association hypothesis between local detections, not a category attribute |
| `spatial_relation(e_i,e_j,t)` | A typed relation such as left-of, above, overlap, inside, or occludes, with a probability distribution |

Material and other poorly supervised attributes are not part of the initial ontology. They can be added through a versioned extension only when their labels and factor semantics are defined.

## 2.2 Image-to-evidence flow

```mermaid
flowchart LR
    I[RGB image and metadata] --> ENC[Multi-scale visual encoder]
    ENC --> DET[Boxes, masks, objectness proposals]
    ENC --> MEAS[Typed class, color, geometry, visibility measurements]

    DET --> ASSOC[Joint assignment model]
    MEAS --> ASSOC
    HIST[Predicted tracks and UKF state] --> ASSOC

    ASSOC --> HYP[Weighted entity-assignment hypotheses]
    HYP --> PROP[Proposition-scoped measurements]
    MEAS --> PROP
    META[Source, time, camera, quality] --> GROUP[Acquisition and dependence groups]
    PROP --> FACT[Calibrated likelihood or measurement factors]
    GROUP --> FACT
    FACT --> BELIEF[FL-RBPF belief update]
```

The encoder produces detections and measurements. It does **not** produce a final object belief. The transformation is:

1. **Detection:** propose boxes, masks, and local measurements. Objectness is a detection measurement, not a final existence posterior.
2. **Association:** compare detections with predicted entities using geometry, motion, sensor metadata, and validated appearance likelihoods. Preserve competing assignments.
3. **Proposition assignment:** attach a class/color factor only to the entity hypothesis selected by that particle’s association assignment.
4. **Factor construction:** produce a proposition-scoped likelihood or a distributional measurement with its source group and calibration scope.
5. **Belief update:** integrate the factor using the assignment hypothesis and the current prior.

For category and color, the factor is a likelihood over the proposition states. The observation supports a state only relative to the likelihoods for its alternatives. There is no generic “support weight.”

For geometry, the encoder outputs a distribution such as:

\[
z_{\mathrm{box}}\mid x_e,\text{camera},q
\sim p_\theta(z_{\mathrm{box}}\mid x_e,\text{camera},q),
\]

where \(q\) includes quality and visibility. The UKF consumes the distribution’s measurement and uncertainty. For a partially occluded object, visible pixels may still produce a class or color likelihood, but the unobserved region does not produce negative evidence.

For a visible track with no detection, RHAN uses the appropriate non-detection likelihood based on \(p_D\). If the object is outside the field of view or fully occluded, non-detection is neutral or appropriately weak; it is not treated as proof of absence.

If appearance information influences both identity and category, the factor producer must model the measurements jointly or conditionally. The initial controlled association example below uses motion/geometry for association and a distinct color/category measurement for the proposition factor. That separation is an explicit example assumption, not a universal property of visual features.

## 2.3 Factor semantics and training

For a finite proposition \(H\) with states \(h\), a factor producer may train a calibrated discriminative posterior \(q_\theta(h\mid z_g,M_g)\) on a known training sampling prior \(\pi_{\mathrm{tr}}(h\mid M_g)\). It converts that posterior to a likelihood factor by:

\[
\phi_g(h)
\propto
\frac{q_\theta(h\mid z_g,M_g)}
{\pi_{\mathrm{tr}}(h\mid M_g)}.
\]

The proportionality constant is common to all \(h\), so it cancels in a posterior update. For a binary proposition, the likelihood ratio is:

\[
\Lambda_g
=
\frac{\phi_g(H=1)}{\phi_g(H=0)}.
\]

A classifier posterior may be used this way **only** with known sampling priors and validated calibration. Otherwise its output is not a justified likelihood factor.

The direct factor-likelihood objective is:

\[
\mathcal L_{\mathrm{factor}}
=
-\sum_g \omega_g
\log q_\theta(h_g^*\mid z_g,M_g),
\]

where \(h_g^*\) is an appropriately labeled target and \(\omega_g\) corrects sampling to the stated training prior where needed. The factor is then tested on held-out data for proper score and likelihood-ratio calibration.

For shared-source groups, the training unit is the **joint group**. For example, a group model may represent:

\[
p_\theta(z_2\mid z_1,H,R=\text{shared source},M)
\]

and combine it with \(p_\theta(z_1\mid H,M)\). It must not train two marginal factors and multiply them as if the reports were independent. Continuous geometry factors are trained with conditional density likelihood, such as Gaussian negative log likelihood with predicted covariance. Detection probability and clutter intensity are trained and evaluated from labeled detections, visibility, and false detections.

### Complementarity and undefined loss removal

There is no separate \(\mathcal L_{\mathrm{comp}}\). Complementarity is learned through the **joint factor-likelihood objective** and assessed by comparing the joint factor’s held-out proper score and decision risk with those of the best single evidence source. It is not enforced by attention or a standalone complementarity bonus.

The revised objective is:

\[
\begin{aligned}
\mathcal L={}&
\lambda_{\mathrm{det}}\mathcal L_{\mathrm{det}}
+\lambda_{\mathrm{assoc}}\mathcal L_{\mathrm{assoc}}
+\lambda_{\mathrm{rel}}\mathcal L_{\mathrm{rel}}
+\lambda_{\mathrm{factor}}\mathcal L_{\mathrm{factor}}\\
&+\lambda_{\mathrm{belief}}\mathcal L_{\mathrm{belief}}
+\lambda_{\mathrm{dyn}}\mathcal L_{\mathrm{dyn}}
+\lambda_{\mathrm{sense}}\mathcal L_{\mathrm{sense}}
+\lambda_{\mathrm{compute}}\mathcal L_{\mathrm{compute}}
+\lambda_{\mathrm{causal}}\mathcal L_{\mathrm{causal}}.
\end{aligned}
\]

Each term is active only when its target has valid provenance. Exact duplicate handling and certified neutral-factor gating remain structural rules, not learned losses. Belief-state supervision complements factor-likelihood supervision; it does not replace it.

---

# 3. Active perception and adaptive computation control loop

## 3.1 Separate action spaces and costs

RHAN distinguishes:

- **Computation action \(c\):** additional processing of an observation already acquired, such as a high-resolution crop, another association pass, or more inference computation.
- **Sensing action \(a\):** acquisition of a new observation, such as a user request, camera movement, another sensor, or waiting for another frame.

The two action types have different outcome models and costs.

Let \(R(B)\) be the minimum expected task loss under belief \(B\), including classification, action, abstention, and escalation. Define:

\[
\begin{aligned}
V_{\mathrm{compute}}(c\mid B)
&=
R(B)
-\mathbb E_{\tilde z\sim p(\tilde z\mid B,c)}
\left[R(B\oplus \tilde z)\right]
-\lambda_c C(c),\\[3pt]
V_{\mathrm{sense}}(a\mid B)
&=
R(B)
-\mathbb E_{o\sim p(o\mid B,a)}
\left[R(B^{a,o})\right]
-\lambda_s C(a)
-\lambda_r\operatorname{Risk}(a).
\end{aligned}
\]

Here \(B\oplus\tilde z\) is a refined interpretation of existing data; \(B^{a,o}\) incorporates a new observation.

A refinement is **not** a new independent witness. It either replaces the earlier factor version or enters a joint model conditioned on the earlier output. The audit record links the revised factor to the same observation.

## 3.2 Runtime control loop

```mermaid
flowchart TD
    O[Receive and validate observation] --> CHEAP[Low-cost encoding and detection]
    CHEAP --> FACT[Preliminary factors and association hypotheses]
    FACT --> B[Update preliminary FL-RBPF belief]
    B --> SCORE[Evaluate decision risk, compute VOI, and sensing VOI]

    SCORE -->|Best positive value is computation| C[Run selected refinement]
    C --> REPLACE[Replace or jointly condition factor version]
    REPLACE --> B

    SCORE -->|Best positive value is sensing| A[Request or acquire observation]
    A --> WAIT[Wait for user, camera, sensor, or environment]
    WAIT --> O

    SCORE -->|No positive value, or budget exhausted| STOP[Decision, abstention, or escalation]
    STOP --> AUD[Record belief, cost, limitations, and computational provenance]
```

At each iteration RHAN evaluates the best available compute and sensing actions against the same task risk:

1. Perform the low-cost perception pass and preliminary belief update.
2. Compute \(R(B)\), uncertainty, conflict, approximation status, and candidate actions.
3. Compare the best valid compute action with the best valid sensing action.
4. Execute the highest-value positive action within safety and resource limits.
5. For computation, refine the existing factor and update from the appropriate checkpoint.
6. For sensing, acquire a genuinely new observation and restart the perception cycle.
7. Stop when neither action has positive net value, a hard budget is reached, or a safety constraint requires abstention/escalation.

The first operational profile permits at most **three optional compute refinements per observation epoch** and at most **two consecutive active requests per task episode**, after which RHAN must answer, abstain, or escalate. A deployment can set stricter budgets.

If the budget is exhausted while useful uncertainty remains, RHAN reports the current belief and marks it computation-limited. It does not force a confident decision.

## 3.3 Separate learning responsibilities

Active sensing and computation have distinct value functions and training data:

- \(\mathcal L_{\mathrm{sense}}\) trains or calibrates the value of a **new observation**, using valid sensor outcome models, controlled interaction, simulation, or supported logged-policy data.
- \(\mathcal L_{\mathrm{compute}}\) trains or calibrates the value of a **refinement of existing data**, using actual refinement outcomes, measured latency/energy, and task outcomes.

A finite-horizon implementation can use separate Bellman targets:

\[
V_h^s(B)=
\min\left\{
R(B),
\min_a
\left[
\lambda_s C(a)+\lambda_r\operatorname{Risk}(a)
+\mathbb E_o V_{h-1}^s(B^{a,o})
\right]
\right\},
\]

\[
V_b^c(B)=
\min\left\{
R(B),
\min_c
\left[
\lambda_c C(c)+
\mathbb E_{\tilde z}V_{b-C(c)}^c(B\oplus \tilde z)
\right]
\right\}.
\]

The initial implementation uses the one-step versions of these values. The sensing model predicts what a new action will observe; the compute model predicts how additional processing will change measurements of already-observed data. They are not one shared action policy.

---

# 4. Fully worked five-view example

This example is a **mathematical illustration**, not a claim about measured RHAN performance or any historical experiment.

## 4.1 Scenario and geometric tracking

Let \(H\) denote the proposition:

> “Entity \(e\) is a red vehicle.”

Before the five views, the belief is:

\[
P(H)=0.20,\qquad O(H)=\frac{0.20}{0.80}=0.25.
\]

The initial tracker uses an image-plane state \(x_t=[u_t,\dot u_t]^\top\), with constant-velocity transition:

\[
F(\Delta)=
\begin{bmatrix}
1&\Delta\\
0&1
\end{bmatrix}.
\]

The five detections occur at image positions approximately \(0.30,0.31,0.38,0.50,0.6095\). The UKF propagates the target track and a nearby competing track. At the fifth view it predicts:

\[
\mu_e=0.60,\qquad
\mu_f=0.70,\qquad
S_e=S_f=0.005,
\]

for the fifth view’s geometric innovation variance.

The fifth view’s measured horizontal position is \(z=0.60946\). The geometry likelihood ratio for assignment to \(e\) rather than \(f\) is:

\[
\frac{p(z\mid A=e)}{p(z\mid A=f)}
=
\exp\left[
\frac{(z-\mu_f)^2-(z-\mu_e)^2}{2S}
\right]
=2.25.
\]

For the example, the assignment prior before that geometric cue is:

\[
P(A_5=e)=0.40,\quad
P(A_5=f)=0.40,\quad
P(A_5=\text{birth/clutter})=0.20.
\]

Applying the geometry likelihoods \(2.25:1:1\) gives unnormalized weights \(0.90,0.40,0.20\), hence:

\[
P(A_5=e\mid\text{geometry})=0.60,\quad
P(A_5=f\mid\text{geometry})=0.2667,\quad
P(A_5=\text{birth/clutter}\mid\text{geometry})=0.1333.
\]

The assignment is therefore uncertain; RHAN does not collapse it to one identity.

The first four detections have high association probability with \(e\) in this controlled example. Their residual assignment uncertainty is assumed to have already been integrated into the factors below. This is an example-specific simplification, not a guarantee of real visual association.

## 4.2 Five evidence factors

Let the evidence likelihood ratio for \(H\) be:

\[
\Lambda_g =
\frac{p(Z_g\mid H=1,\text{metadata})}
     {p(Z_g\mid H=0,\text{metadata})}.
\]

| View | Condition | Factor used for \(H\) |
|---|---|---:|
| \(V_1\) | Clean, target-associated | \(\Lambda_1=4\) |
| \(V_2\) | Clean, same acquisition source as \(V_1\) | Conditional ratio \(\Lambda_{2\mid1}=1.5\) |
| \(V_3\) | Degraded, but still informative | \(\Lambda_3=1.3\) |
| \(V_4\) | Partly occluded; visible evidence opposes \(H\) | \(\Lambda_4=0.5\) |
| \(V_5\) | Geometry supports \(e\) with probability \(0.60\); color evidence is informative only if assigned to \(e\) | Conditional ratio \(3\) if \(A_5=e\), otherwise \(1\) for \(H_e\) |

### The dependent pair \(V_1,V_2\)

Because \(V_1,V_2\) share an acquisition source, RHAN uses the joint factor:

\[
\begin{aligned}
\Lambda_{12}
&=
\frac{p(Z_1,Z_2\mid H=1,R=\text{shared source})}
     {p(Z_1,Z_2\mid H=0,R=\text{shared source})}\\
&=
\frac{p(Z_1\mid H=1)}{p(Z_1\mid H=0)}
\cdot
\frac{p(Z_2\mid Z_1,H=1,R)}
     {p(Z_2\mid Z_1,H=0,R)}
=4\times1.5=6.
\end{aligned}
\]

The second ratio is conditional on the first observation. The product is a chain-rule evaluation of one joint likelihood; it is **not** an independence assumption. Naively multiplying two marginal likelihood ratios of 4 would produce 16 and overstate the evidence.

The degraded third view has a small factor, \(\Lambda_3=1.3\). Its higher measurement uncertainty is represented in its measurement distribution; “degraded” is not treated as synonymous with “unreliable.”

The fourth view is partly occluded but still contains a visible patch that opposes \(H\), giving \(\Lambda_4=0.5\). The occluded area itself contributes no negative evidence.

## 4.3 Belief updates through \(V_4\)

For a binary proposition, odds update by multiplying likelihood ratios.

| Step | Odds | Posterior \(P(H)\) |
|---|---:|---:|
| Prior | \(0.25\) | \(0.2000\) |
| Joint \(V_1,V_2\) factor, \(\times6\) | \(1.50\) | \(0.6000\) |
| Degraded \(V_3\), \(\times1.3\) | \(1.95\) | \(0.6610\) |
| Partly contradictory \(V_4\), \(\times0.5\) | \(0.975\) | \(0.4937\) |

The posterior after four views is not “fixed” by the first three. \(V_4\) weakens the belief and leaves explicit opposing evidence.

## 4.4 Marginalizing the fifth view’s identity

Let \(G_5\) be the fifth view’s geometry and \(C_5\) its class/color measurement. By assumption, the association cue \(G_5\) is based on motion and geometry, while \(C_5\) is the proposition measurement.

Conditional on \(A_5=e\), the fifth view has likelihood ratio 3 for \(H_e\). If it is assigned to another entity or to birth/clutter, it has likelihood ratio 1 for \(H_e\). Marginalizing over the association distribution gives:

\[
\Lambda_5
=
0.60(3)+0.2667(1)+0.1333(1)=2.2.
\]

Thus:

\[
O(H\mid V_{1:5})=0.975\times2.2=2.145,
\qquad
P(H\mid V_{1:5})=\frac{2.145}{1+2.145}=0.6820.
\]

The class measurement also updates the identity posterior. Before that class measurement, \(P(A_5=e\mid G_5)=0.60\). The unnormalized joint masses after incorporating \(C_5\) are proportional to:

| | \(A_5=e\) | \(A_5\neq e\) | Total |
|---|---:|---:|---:|
| \(H\) | \(39/79\times0.60\times3\) | \(39/79\times0.40\) | \(85.8/125.8\) after normalization |
| \(\neg H\) | \(40/79\times0.60\) | \(40/79\times0.40\) | \(40/125.8\) after normalization |

Equivalently, after removing a common scale, the four masses are \(70.2,15.6,24,16\). Therefore:

\[
P(H\mid V_{1:5})=\frac{85.8}{125.8}=0.6820,
\qquad
P(A_5=e\mid V_{1:5})=\frac{94.2}{125.8}=0.7488.
\]

RHAN has neither discarded the identity alternative nor treated the fifth view as a certain observation of \(e\).

The final log-odds are:

\[
\log O(H\mid V_{1:5})
=
\log(0.25)+\log 6+\log 1.3+\log 0.5+\log 2.2.
\]

The conflict record retains the positive factors and the opposing \(V_4\) factor. If \(V_1,V_2\) were incorrectly treated as independent, \(\Lambda_{12}=16\) and the final posterior would be \(0.8512\), an unjustified increase from \(0.6820\).

## 4.5 Whether RHAN should request another view

Suppose the task permits “yes,” “no,” and “abstain,” with abstention loss \(0.30\). At \(P(H)=0.6820\), either forced classification has error greater than \(0.30\), so the current Bayes action is abstention with risk \(R(B)=0.30\).

A candidate side view has a calibrated example outcome model with sensitivity \(0.85\) and specificity \(0.85\). The predicted outcomes are approximately:

\[
P(+)=0.6274,\qquad P(H\mid+)=0.9239,
\]
\[
P(-)=0.3726,\qquad P(H\mid-)=0.2746.
\]

After either result, the classification risk is below the abstention loss. The expected classification risk after this view is:

\[
0.85\text{-sensitivity/specificity test error}=0.15.
\]

With acquisition cost \(0.04\) and acquisition risk cost \(0.01\):

\[
V_{\mathrm{sense}}
=
0.30-0.15-0.04-0.01
=0.10>0.
\]

Suppose, meanwhile, a high-resolution crop of the existing image is predicted to lower risk by only \(0.03\), at compute cost \(0.04\). Then:

\[
V_{\mathrm{compute}}=0.03-0.04=-0.01.
\]

The scheduler requests the side view rather than spending more computation on the existing image. If that view is unavailable, RHAN abstains or escalates. These values illustrate the decision calculation; they are not measured RHAN results.

---

# 5. Causal reasoning: model, training, and validation

## 5.1 Structural causal model registry

Predictive dynamics and causal mechanisms are separate model interfaces. A predictive transition model

\[
p_\theta(S_{t+1}\mid S_t,a_t)
\]

does not, by itself, establish the effect of an intervention.

RHAN adds a versioned **Structural Model Registry**. A causal model record includes:

- Variables, units, and time semantics.
- Directed graph and parent sets.
- Structural equations and noise distributions.
- Supported interventions.
- Identification assumptions, including confounding assumptions.
- Data provenance, model version, and validated scope.
- Unsupported or non-identified queries.

For an intervention, RHAN answers a distributional query:

\[
p(Y\mid \operatorname{do}(X=x),E).
\]

For a counterfactual query it uses abduction–action–prediction:

1. Infer a distribution over latent/exogenous state from actual evidence.
2. Replace the intervened variable’s structural mechanism.
3. Propagate the same inferred exogenous state through the modified model.
4. Aggregate the resulting outcomes across belief particles.

If the graph or assumptions are not supported, the output is a sensitivity range or **not identified**. Attention weights and ordinary predictive correlations are not causal evidence.

A camera movement is an intervention on the **observation process**. A physical action that changes the environment is an intervention on the **world**. Those mechanisms and risks are modeled separately.

## 5.2 Causal learning and validation

Where suitable intervention data exist, mechanism parameters can be trained with:

\[
\mathcal L_{\mathrm{causal}}
=
-\sum_i
\log p_\theta
\left(
Y_i\mid \operatorname{Pa}(Y_i),
\operatorname{do}(X_i=x_i),M_i
\right).
\]

Known synthetic structural models can provide counterfactual consistency targets. Observational data alone do not establish an intervention effect without the corresponding identification assumptions.

Causal validation must include:

- Exact recovery of known interventions in controlled or synthetic structural models.
- Held-out interventional predictive scores and interval coverage where intervention labels exist.
- Sensitivity tests for unmeasured confounding and model misspecification.
- Correct “not identified” behavior when the query cannot be supported.
- Separate evaluation of observational prediction and interventional prediction.

A model that predicts future observations well has not thereby passed causal validation.

---

# 6. Milestone and interface amendments

## 6.1 Revised milestone responsibilities

| Milestone | Required amendment | Acceptance emphasis |
|---|---|---|
| **A — Reliable visual foundation** | Implement `visual-ontology-v1`, measurement distributions, observation provenance, detection probability, and initial image-plane UKF state | Verify that a frame becomes typed measurements and factors; unknown metadata remains unknown |
| **B — Evidence intelligence core** | Train direct factor likelihoods, group likelihoods for supported shared-source regimes, and reliability models; implement duplicate canonicalization | Validate likelihood-ratio calibration, group NLL, duplicate behavior, and explicit out-of-scope behavior |
| **C — Belief-state intelligence** | Implement the specified FL-RBPF, assignment prior, births/deaths/clutter, particle diagnostics, and fixed-lag smoother | Compare against exact enumeration on small finite cases; test assignment alternatives, missed detections, and bounded memory |
| **D — Object-centric world modeling** | Use the same entity state for perception and prediction; add prediction-error updates and the causal-model registry interface | Validate filtering/smoothing, predictive calibration, and distinction between predictive and causal outputs |
| **E — Adaptive perception** | Implement separate compute and sensing value models and the control loop in §3 | Verify decisions against passive and fixed-compute baselines at matched cost and risk |
| **F — Multimodal integration** | Add typed encoders and joint factors while preserving modality, source, clock uncertainty, and dependence | Validate missing, asynchronous, and contradictory modalities without blind feature concatenation |
| **G — Unified RHAN** | Integrate factors, belief, world model, memory, decision, active sensing, compute policy, and audit | Verify end-to-end versioned provenance and budget-aware abstention |
| **H — Causal and counterfactual validation** | Implement structural mechanisms, intervention queries, and abduction–action–prediction over the belief state | Pass controlled SCM and interventional tests; otherwise return sensitivity or “not identified” |

Milestone H is an explicit implementation milestone, not an assumption that causal capability emerges automatically from Milestone D.

## 6.2 Interface additions

The `EvidenceFactor` interface must include:

- Proposition scope and state vocabulary.
- `likelihood_ratio`, `normalized_density`, or other explicit likelihood semantics.
- Source-group and dependence-model references.
- Training prior used for any posterior-to-likelihood conversion.
- Quality, visibility, calibration scope, and model version.
- Observation IDs and the factor version it replaces, if any.

The `AssociationBelief` interface must expose:

- Candidate entity, birth, re-identification, and clutter probabilities.
- Assignment constraints and gating basis.
- Survival, visibility, and missed-detection contributions.
- Assignment-search truncation and mass-coverage status.

The `BeliefSnapshot` must expose:

- Particle count, ESS, distinct identity hypotheses, and approximation status.
- Fixed-lag window and smoother status.
- Current categorical and continuous state distributions.
- Conflict and unresolved-dependence records.

The compute and sensing proposals must use separate types, costs, and outcome models.

## 6.3 Updated inference acceptance gates

These are **future release targets**, not present results:

- On small controlled models where exact enumeration is feasible, the FL-RBPF posterior should meet a predeclared KL target against exact inference; any failure is reported by model family and particle budget.
- Assignment posterior tests must cover births, deaths, clutter, missed detections, occlusion, competing identities, and cross-camera assignment constraints.
- Static evidence factors must produce the same target posterior under canonical reordering within the specified numerical tolerance; particle/resampling approximation sensitivity is reported.
- If the assignment search reaches its cap without a useful tail-mass bound, the output must be marked incomplete.
- Fixed-lag inference memory must remain bounded by the configured lag and particle budget; the external ledger’s retention policy is evaluated separately.
- Active sensing and computation are tested separately and jointly against passive and fixed-budget baselines.
- Causal acceptance is gated by interventional or known-SCM tests; predictive performance cannot substitute for it.

## 6.4 Research boundaries and claims status

The worked example above is a mathematical illustration only. It does not change historical results or authorize new experiments.

In particular:

- Stage 1C’s negative result remains unchanged.
- Stage 1D remains conditional pending its preregistration amendment.
- The M2 pilot remains non-confirmatory.
- Reference-model errors are not objective reliability labels.
- Provenance grouping and source-dependence models require valid visual acquisition information before transfer to ordinary images.
- Historical artifacts and exposed test sets are not modified or used for new confirmatory claims.
- CO3D supplies only the labels and provenance it actually contains; missing reliability, dependence, or reference-posterior targets must not be assumed.

This amendment makes the architecture and implementation target more precise. It does **not** upgrade any capability from “specified” to “implemented,” “functionally verified,” “experimentally demonstrated,” “generalized,” or “operationally validated.”