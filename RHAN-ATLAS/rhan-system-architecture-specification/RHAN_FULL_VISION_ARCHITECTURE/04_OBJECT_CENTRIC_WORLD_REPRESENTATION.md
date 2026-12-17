# 04 — Object-Centric World Representation (EAE)

## 1. Decision

RHAN's object-centric mechanism is a **Persistent Entity Table with Probabilistic Slot Association (PET-PSA)**:

* **Proposal:** *Invariant Slot Attention* over ETI tokens produces per-observation **object proposals** (slots) conditioned on prior entity slots (query initialisation from the entity table, plus $M_{\mathrm{new}}$ free slots).
* **Persistence:** a **table of entity hypotheses** with per-entity latent state $\mathbf s^k=(\mathbf h^k,\mathbf z^k)$ (the world-model state, file 11).
* **Association:** a *probabilistic assignment* with an explicit "new entity" and "clutter/background" option, solved by soft-assignment inference with geometric and appearance likelihoods.
* **Relations:** a **sparse scene graph** over entities with geometric relation features plus learned relation beliefs.

Rejected: (i) pure slot attention without persistence (no identity across views), (ii) detection+tracking with hard assignment (discards identity uncertainty), (iii) dense scene-graph transformers (cost, no auditability), (iv) NeRF-style implicit scenes as the core (not needed for inference; may be used as an optional geometric prior).

## 2. Entity hypothesis

An entity hypothesis $k$ has:

| Component | Representation | Epistemic type |
|-----------|----------------|----------------|
| Identity descriptor | $\mathbf f^k\in\mathbb R^{128}$ appearance-identity embedding; an *identity posterior* over merge/split hypotheses | Learned + probabilistic |
| Category belief | Dirichlet over taxonomy (hierarchical) | Probabilistic (file 08) |
| Attribute beliefs | Per-attribute categorical or Gaussian mixtures (colour, material, state) | Probabilistic |
| Geometry | Position $\mathbf x^k\in\mathbb R^3$ with covariance, orientation $\in SO(3)$ (via 6D rep + covariance), extent (3D box/ellipsoid) | Probabilistic (Gaussian / matrix-Fisher) |
| Appearance model | Slot feature memory per viewpoint bin (24 bins) | Learned |
| Visibility | $v_{ik}\in[0,1]$ per observation | Estimated |
| Persistence | Existence probability $\varrho^k$ and last-seen time | Probabilistic |
| Dynamics state | $\mathbf s^k$ | Learned |

## 3. Proposal generation

For observation $i$ with tokens $\mathbf T_i$ and prior slot queries $\mathbf q^k=W_q\mathbf h^k_{t|t-1}$ (predicted state, **not** posterior) plus $M_{\mathrm{new}}=4$ learned free queries:

$$
\mathbf A=\mathrm{softmax}_{\text{slots}}\!\Big(\tfrac{\mathbf Q\,\mathbf T_i^\top}{\sqrt d}\Big),\qquad
\mathbf u_{ik}=\mathrm{GRU}\!\big(\mathbf q^k,\;\textstyle\sum_j \bar A_{kj}\mathbf v(\mathbf t_{ij})\big),
$$
iterated 3 times with *invariant* (relative-position) encodings so slots are equivariant to translation/scale in the image. The result: proposal slots $\{\mathbf u_{ik}\}$ with attention masks $\mathbf A_k$ over image patches, a predicted box/mask, and a 3D pose estimate if depth/pose available.

**Important:** slot attention weights are a *grouping mechanism*, not evidence. They are never used as evidence weights or explanations.

## 4. Association posterior

For proposal $u$ (index $(i,j)$) and entity hypotheses $k\in\{1..K_t\}\cup\{\text{new},\text{bg}\}$:

$$
a_{u,k}\;\propto\;\underbrace{p(\mathbf f_u\mid k)}_{\text{appearance}}\;\cdot\;\underbrace{p(\mathbf x_u,\mathrm{pose}_u\mid \mathbf s^k_{t|t-1},\mathrm{cam}_i)}_{\text{geometry}}\;\cdot\;\underbrace{p(\text{vis}_{ik})}_{\text{occlusion}}\;\cdot\;\underbrace{\varrho^k}_{\text{existence prior}}
$$

with $p(\mathbf f_u\mid k)$ a von-Mises–Fisher-like likelihood against the entity's identity descriptor, $p(\mathbf x_u\mid\cdot)$ a Gaussian in 3D (or 2D reprojected when no depth), and the new-entity prior $a_{u,\text{new}}\propto\alpha_0\,p_{0}(\mathbf f_u)$ (Chinese-restaurant-process-style with concentration $\alpha_0$).

A **one-to-one constraint** (within one image, two proposals can't be the same entity unless the entity is split/occluded) is enforced as a *soft assignment via Sinkhorn normalisation* over a cost matrix with dustbin rows/columns (the new/bg options), $T=20$ iterations, temperature learned, then *sampled* (Gumbel–Sinkhorn) for the relation-marginalised downstream inference. Uncertain assignments (max $a_{u,k}<0.8$) are **retained as hypotheses** and propagated: downstream evidence is weighted by $a_{u,k}$ and flagged `IDENTITY_UNCERTAIN`.

## 5. Distinguishing "same object" from "visually similar object"

Appearance similarity alone is *insufficient* by decision. The association likelihood requires **geometric consistency**:

* *Multi-view geometric check:* with known camera poses (CO3D), the proposal's ray must intersect the entity's 3D extent with uncertainty; otherwise the geometry likelihood collapses, and a visually identical object at another location becomes a **new entity hypothesis**.
* *Without geometry:* identity is flagged `APPEARANCE_ONLY`, the association confidence is capped by a learned *discriminability* score (computed from the entity's distinctiveness vs. the gallery of known similar entities in memory), and the sufficiency score penalises it (file 16).
* *Hard negatives in training:* same-category different-instance pairs (CO3D has instance-level sequences) supply explicit negatives (Stage 2, file 17).

## 6. Update and creation of entities

```mermaid
stateDiagram-v2
  [*] --> Candidate: proposal assigned to NEW
  Candidate --> Active: existence posterior above birth threshold (k independent observations or one high-quality)
  Candidate --> Discarded: not re-observed within window
  Active --> Active: observed and associated, update
  Active --> Occluded: expected visible but not observed (explained by occlusion)
  Occluded --> Active: re-observed
  Occluded --> Lost: existence posterior below death threshold
  Active --> Split: identity posterior favours two entities
  Active --> Merged: identity posterior favours same entity as another
  Split --> Active
  Merged --> Active
  Lost --> [*]
  Discarded --> [*]
```

* **Birth:** a Candidate becomes Active if $\varrho^k=p(\text{exists}\mid\text{evidence})>\varrho_{\mathrm{birth}}=0.7$ (calibrated on validation), with the evidence for existence computed through the same ledger/relations mechanism (independent observations count more).
* **Update:** the entity state is updated by the world-model filter (file 11) with the association-weighted proposals; the appearance model per viewpoint bin is updated by EMA with weight $a_{u,k}\cdot v_{ik}$.
* **Merge/Split:** identity hypotheses are *explicitly maintained* as alternative hypotheses (a merge hypothesis is a *relation* between entities, with posterior); merging is committed only when the posterior exceeds $0.9$ and no conflicting geometric evidence exists; otherwise both hypotheses persist with a `IDENTITY_UNRESOLVED` question in $\mathcal Q$.
* **Death:** existence probability is decayed by the *predicted persistence* from PWM (an entity predicted to be static decays slowly) and by absence-when-expected evidence (negative evidence is real evidence).

## 7. Occlusion and partial observation

* Visibility $v_{ik}$ is estimated from depth ordering (when available), mask overlap, and a learned visibility head. When $v$ is low, **the likelihood of absence is not informative** about the entity; attribute evidence from partially visible regions is weighted by its *visible-part coverage* through the reliability *informativeness* factor (file 09).
* Partial observations produce **partial evidence**: the evidence head outputs a log-evidence vector over propositions with an explicit "uninformative" mass; it can say "not enough visible to say."
* **Amodal state:** the world model maintains the full entity state even when occluded; entries are tagged PREDICTED while unobserved.

## 8. Scene graph and relations between objects

* **Geometric relations** (deterministic, computed from state): distance, relative direction, containment, support, contact (via 3D extents) with propagated uncertainty (Monte Carlo over pose posterior, 32 samples).
* **Semantic relations** (learned): "on", "inside", "next to", "part of", "attached to" — edge belief $\beta_{kl}^{r}\in[0,1]$ given by a relation head over concatenated slot states and geometric features, supervised by geometric pseudo-labels (derivable from 3D) plus human annotations.
* **Sparsity:** edges only between entities whose predicted extents are within $\kappa$ metres (or 2D overlap when no 3D); max degree $k=6$.
* The scene graph is part of $B_t$ (as $\mathcal G_t$) and of the world-model state; relation edges have existence probabilities and can be revised.

## 9. Temporal continuity

Continuity is inferred through the world-model transition prior: association likelihood uses $\mathbf s^k_{t|t-1}$ (predicted), so entities are *expected* where dynamics predict them. Violation of expectation produces surprise (file 11) and triggers an identity re-evaluation (merge/split/new).

## 10. Localisation

Localisation outputs per entity per view: 2D mask (from slot attention + lightweight mask decoder, supervised by CO3D masks), 2D box, optional 3D box. Localisation uncertainty is carried as covariance and mask-entropy. Acceptance metrics: mask IoU, box AP, 3D centre error (file 24).

## 11. Initial configuration (CO3D)

* Single dominant object per sequence plus background clutter → $K\le 3$ entities per sequence (target + distractors).
* Camera poses and masks from CO3D used as geometric constraints and weak supervision; depth only sparse/derived.
* Cross-sequence same-category-different-instance negatives for identity training.

## 12. Interfaces

* **In:** `ETI`, `OR`, `EntityTable(t|t-1)`, `Camera`.
* **Out:** `AssociationResult{proposals[], a[u,k], new_entities[], visibility[], identity_questions[], sample_assignments[S]}`, updated `EntityTable`.
* Schema: file 20.

## 13. Limitations

* Without depth or pose, identity is appearance-based and capped (explicit penalty).
* Slot attention is known to struggle with highly textured real scenes; initial scope is object-dominant images.
* Identity merge/split posteriors are validated only with instance-labelled data.
