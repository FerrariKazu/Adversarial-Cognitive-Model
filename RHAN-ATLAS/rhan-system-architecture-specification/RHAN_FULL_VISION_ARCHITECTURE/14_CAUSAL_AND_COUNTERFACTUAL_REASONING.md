# 14 — Causal and Counterfactual Reasoning

## 1. Principle

RHAN keeps four epistemic categories strictly apart: **observed**, **inferred**, **predicted**, **hypothetical**. A counterfactual answer is *hypothetical* and carries an **identifiability tag** stating what assumptions make it meaningful. Attention weights, slot masks and embedding proximity are *never* presented as causal explanations.

## 2. Three families of counterfactual query

| Family | Question type | Engine | What it needs | Rigour |
|--------|---------------|--------|---------------|--------|
| **E — Evidential** | "What would the belief be if observation $i$ were absent / source $s$ were untrusted / items $i,j$ were the same source?" | **Ledger recomputation** (ELA + BSM) | Nothing beyond the ledger and relation samples | **Exact** w.r.t. the model (not "causal" in the world sense; it is model-based sensitivity) |
| **P — Perceptual/acquisition** | "What would we expect to observe from viewpoint $v$ / with modality $m$?" | PWM viewpoint dynamics + evidence simulator | PWM trained on view-conditioned data | Predictive (not interventional on the world) |
| **W — World-causal** | "What would happen to entity $k$ if we moved/removed/added object $l$?" | PWM with causal layer, abduction–action–prediction | Causal assumptions (below) | Valid only under stated identifiability |

Family E is the most reliable and is available from Milestone B. Family P from Milestone D/E. Family W is gated by causal evidence and is *not* a day-one capability.

## 3. Intervention representation

```
Intervention {
  id, family: E | P | W,
  operator: SET_STATE | APPLY_ACTION | REMOVE_ENTITY | ADD_ENTITY |
            CHANGE_VIEW | CHANGE_MODALITY |
            REMOVE_EVIDENCE | SET_TRUST | SET_RELATION,
  target: entity/attribute/evidence/source,
  value: distribution or point,
  time: t_int, duration,
  assumptions: [assumption_id...],
  scope: {entities that may be affected, per assumed graph}
}
```

Operators map to *surgery* on the computation: for W-family, $\mathrm{do}(\mathbf x^k:=x)$ replaces the transition for that cell with the intervention value and removes incoming dependence; for E-family, deletes/overrides ledger entries; for P-family, supplies the action input $\mathbf a$ and camera context.

## 4. Structural model assumptions

The world model defines a *structural causal model over entity states*:
$$
\mathbf s_t^k=f_\theta\big(\mathbf s_{t-1}^k,\ \{\mathbf s_{t-1}^l\}_{l\in\mathrm{pa}(k)},\ \mathbf a_t,\ \boldsymbol\epsilon_t^k\big),\quad \boldsymbol\epsilon_t^k\sim p(\boldsymbol\epsilon).
$$
The parent set $\mathrm{pa}(k)$ is the sparse neighbourhood $\mathcal N(k)$ of PWM. **Assumptions required for W-family answers (all recorded):**

| Level | Assumption | Source of justification | Output tag |
|-------|-----------|-------------------------|------------|
| **L0** | None (observational data only, no assumed graph) | — | W-family queries return `UNIDENTIFIED` (no numeric answer) |
| **L1** | *Spatial-proximity graph with no hidden confounders* | Assumed (documented) | `ASSUMED(L1)`: answer given with explicit disclaimer and wide uncertainty; can be wrong |
| **L2** | Interventional data in the relevant region of state space (simulator or controlled platform) | Experiments | `IDENTIFIED_WITHIN_SUPPORT`: valid for interventions similar to those seen; outside support → `UNIDENTIFIED` |
| **L3** | Known physics/simulator-based SCM | Engineering | `IDENTIFIED(MODEL)` conditional on model validity |

The system never silently upgrades a level. The default for real unlabelled video is L0/L1.

## 5. Counterfactual query procedure (abduction–action–prediction)

```mermaid
flowchart LR
  Q["Counterfactual query: factual B_t, intervention I, outcome cell"] --> V{"Identifiability check"}
  V -- "UNIDENTIFIED" --> R1["Return UNIDENTIFIED with reason"]
  V -- "ok" --> AB["Abduction: infer posterior over noise eps given factual observations (filtered state and residuals)"]
  AB --> AC["Action: apply operator surgery to transition"]
  AC --> PR["Prediction: roll out M particles under modified SCM, same eps posterior"]
  PR --> UN["Propagate uncertainty: eps posterior, graph hypotheses, dynamics ensemble, belief uncertainty"]
  UN --> OUT["Answer tagged HYPOTHETICAL with identifiability, assumptions, factual-vs-counterfactual difference"]
```

* **Abduction:** with the learned (reparameterised) transition, $\boldsymbol\epsilon$ posterior is the posterior over the stochastic latent increments consistent with the factual filtered trajectory (obtained from $q_\phi$ residuals). Facts observed (OBSERVED cells) are *held fixed*; counterfactuals act on the *noise-conditioned* trajectory — this is what distinguishes a counterfactual from an interventional prediction.
* **Prediction:** roll-outs reuse the same noise posterior under the modified structure.
* **Uncertainty** combines: noise posterior width, mixture over assumed graph hypotheses (at L1, graph is uncertain: include the proximity graph with $k\in\{3,6,10\}$ and an "edge-dropout" ensemble), dynamics ensemble variance, and the factual belief uncertainty $B_t$.
* The output reports the **difference** $\Delta=\text{counterfactual}-\text{factual}$ with its interval, not just the counterfactual value.

## 6. Interaction with the belief state and world model

* The **factual** belief is never modified by a counterfactual query: queries run on a *copy-on-write branch* `B^{cf}` with all cells tagged HYPOTHETICAL; nothing flows to the ledger, episodic memory, or semantic memory.
* Family E queries return a *what-if belief* with the same data structure; the DAG can use it to decide whether a given observation matters (e.g., "would removing source $s$ change the decision?" — which is the **dominance test** of file 06 reused).
* Plans: VCC may use P-family simulations; planners (embodied) may use W-family only if identifiability ≥ L2 for the action class, else restrict to P-family.

## 7. Evidence provenance in counterfactuals

Every counterfactual output lists: factual ledger items it depends on, assumption ids, PWM version, number of particles, graph hypotheses, and whether any cell used was PREDICTED (not observed). This keeps "what was observed / inferred / predicted / hypothetical" separable even inside a counterfactual.

## 8. Training and validation

* **Training signals** (file 18): *null-intervention consistency* (intervening with the factual value reproduces the factual trajectory), *locality* (intervening on an entity outside $\mathrm{pa}(k)$'s ancestors leaves $k$ unchanged within tolerance), *composition* (sequential identical interventions equal a single one), *intervention-data likelihood* in simulators where the SCM is known (L2/L3 training).
* **Validation:** only in simulators with known SCM (counterfactual ground truth exists) — error of counterfactual predictions vs. simulator counterfactual; calibration of intervals; **negative control:** on L0 data, the system must return `UNIDENTIFIED`, tested with queries it should refuse.
* Real-world counterfactual claims **cannot be validated** without interventions; none is claimed.

## 9. Limitations
* Hidden confounders break L1; the system cannot detect them from observation alone.
* Counterfactual validity of a learned latent model depends on the structural interpretation of its latents, which is only supervised in simulation.
* Family W is the lowest-maturity capability; its claim ceiling is "functionally verified in simulation."
