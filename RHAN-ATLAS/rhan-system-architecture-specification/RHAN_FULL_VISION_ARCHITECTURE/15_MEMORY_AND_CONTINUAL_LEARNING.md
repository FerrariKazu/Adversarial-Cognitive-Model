# 15 — Memory and Continual Learning (MAS)

## 1. Principle

Memory is **derived from the ledger wherever possible**, so that errors can be traced and removed. Nothing enters long-term knowledge on the basis of a single confident belief.

## 2. The five memories

```mermaid
flowchart TB
  subgraph LEDGER["Immutable substrate"]
    EP["Episodic memory: ORs, embeddings, relations, belief snapshots (append-only)"]
  end
  subgraph DERIVED["Derived stores (recomputable from ledger refs)"]
    SEM["Semantic memory: category and attribute prototypes, relation priors"]
    UPM["Uncertainty and provenance memory: source and type reliability, error correlations"]
    WSM["World-state memory: live entity table and scene graph"]
  end
  PROC["Procedural memory: perception and inference strategies (versioned policy parameters)"]
  EP --> SEM
  EP --> UPM
  EP --> WSM
  EP --> PROC
  SEM -. "priors" .-> WSM
  UPM -. "priors" .-> EP
```

| Memory | Contents | Structure | Write | Retrieve | Expire | Conflict handling |
|--------|----------|-----------|-------|----------|--------|-------------------|
| **Episodic** | OR, tokens/embeddings, relation graphs, belief snapshots per epoch, decisions, predictions, outcomes, acquisition context | Append-only content-addressed log + vector index (ANN) + relational index (entity, time, source, session) | Every accepted OR; every epoch's snapshot | By id, entity, time window, similarity (diagnostic), provenance | Raw blobs tiered to cold storage after $T_{\mathrm{hot}}$; *records never deleted* (retraction events instead); privacy-driven deletion supported via **tombstone + cascade** | Not applicable (immutable); contradictions are separate records |
| **Semantic** | Per-category prototype distributions (Gaussian in identity space), attribute distributions, relation priors, taxonomy | Hierarchical Bayesian posteriors with sufficient statistics **and ledger back-pointers**; each statistic is a sum over contributing episodes | Only via consolidation (§3) | Prior supply to EAE/ELA; nearest-prototype retrieval | Decay of low-support entries; never decays well-supported ones | New data contradicting a prototype → widen/branch (multi-modal categories) rather than overwrite |
| **World-state** | Currently tracked entities, scene graph, PWM states, open questions, branches | Live table keyed by entity id | Each epoch by BSM/PWM | Per query / per association | **Persistence-based:** TTL derived from predicted persistence and existence posterior; archived to episodic on expiry | Branches/identity hypotheses kept until resolved |
| **Procedural** | Compute policy, VOI policy, calibration maps, strategy statistics ("which tier resolved which conflict type") | Versioned parameter bundles + performance records | Offline updates after validation gate | By task/context | Superseded versions retained for rollback | A/B and shadow evaluation before promotion |
| **Uncertainty & provenance** | Per source/sensor/session/type/modality: Beta posteriors of reliability and trust, empirical error correlation (for $\rho$), calibration per domain | Conjugate sufficient statistics with ledger back-pointers | After outcomes or verified labels only | ERP, ELA trust estimator | Time-weighted forgetting (non-stationary sources) with window $T_{\mathrm{src}}$ | Provisional (quarantined) vs. committed updates |

## 3. Consolidation to semantic knowledge

An episodic belief is promoted to semantic memory only if **all** hold:

1. **Independent corroboration:** supported by $\ge m_{\min}=3$ *independent source clusters* (from ERP, with $\rho$ posterior upper bound below threshold).
2. **No open or persistent conflict** on the proposition.
3. **Calibrated confidence** above $p_{\mathrm{cons}}=0.98$ at an operating point whose empirical precision was audited on held-out labelled data ($\ge0.98$ with CI).
4. **Sufficiency satisfied** at risk profile HIGH.
5. **Not derived from RHAN-requested evidence only** (guards against self-reinforcement: at least one cluster must be of `acquisition_context ≠ RHAN_REQUESTED`).
6. Passes a **quarantine period**: stored as `PROVISIONAL` for $T_{\mathrm{q}}$ epochs/days; during quarantine it affects priors only with reduced weight (0.25).

Where ground-truth labels exist (human or dataset), they override beliefs, with the label itself stored with its provenance.

## 4. Truth maintenance and invalidation

* Every derived statistic keeps a **dependency set** of ledger ids (a justification graph).
* `retract(or_id | source_trust | relation_claim)` triggers: (1) mark affected ledger entries; (2) recompute affected beliefs and open questions; (3) recompute semantic statistics by subtracting contributions (sufficient statistics support exact subtraction); (4) recompute provenance memory entries; (5) invalidate cached predictions that depended on them; (6) append a **cascade record** to the audit trace.
* **Belief revision of stored beliefs:** world-state and semantic entries can be revised by new evidence through the same BSM machinery (they are not frozen).
* **Invalidation test:** a unit-level property — retracting an observation and recomputing yields the same belief as never having seen it (bitwise for static, exact-equation tests for sufficient statistics).

## 5. Safeguards against incorrect permanent knowledge

| Hazard | Safeguard |
|--------|-----------|
| Single-source error becomes "fact" | Independence requirement (≥3 clusters) |
| Self-training feedback loop | RHAN's own beliefs are not used as training labels unless they meet the *pseudo-label criteria* (consolidation criteria + audit precision) **and** are tagged `PSEUDO`; training-time mixing ratio capped (≤10%) |
| Source punished wrongly | Provisional trust updates (file 10 §5) |
| Drift/forgetting | Replay + monitoring (§6) |
| Poisoning | Quarantine + anomaly detection on source-level error statistics + human review queue |
| Privacy | Tombstone + cascade deletion; embedding deletion from index |

## 6. Continual learning of model parameters

**What may change online (without retraining):** provenance memory statistics, semantic prototypes, calibration maps (via sliding-window recalibration), entity tables.

**What changes only through gated offline updates:** encoder adapters, heads, PWM, policies.

Offline continual-learning protocol:

* **Parameter isolation:** per-domain LoRA adapter sets on the frozen backbone; a router selects/blends adapters by domain-likelihood (epistemic-uncertainty-aware); heads are shared with *small-learning-rate* updates.
* **Replay:** an episodic replay buffer, reservoir sampling stratified by (domain, difficulty, conflict, source type), including *hard cases* (conflicts, surprises). Replay ratio 30–50%.
* **Regularisation:** function-space distillation to the previous model on replayed inputs (outputs: posteriors, relation probabilities, $\rho$), plus EWC-style penalties on heads.
* **Structural parts are frozen by design:** canonicalisation, gate, aggregation formula — there is nothing to forget.
* **Promotion gate (shadow deployment):** a candidate is promoted only if (i) non-inferior (margin 1 pp / ECE +0.01) on *all* previously validated suites (backward transfer), (ii) improves target distribution, (iii) passes invariance/structural regression tests, (iv) calibration holds. Otherwise rolled back.
* **Forgetting metric** tracked per capability.

## 7. Retrieval used by inference

* EAE queries *appearance memory* for identity descriptors (per viewpoint bin).
* ELA queries *provenance memory* for $\tau$ and type-level $\rho$ priors.
* BSM uses *semantic memory* priors for categories/attributes (cold-start: broad priors).
* VCC queries *procedural memory* for strategy statistics and episodic memory for analogous past situations (as *diagnostic hints*, not evidence).
* **Retrieved episodes never become evidence for the current question** unless they refer to the same entity with valid association; retrieval similarity is diagnostic.

## 8. Interfaces
`MemoryWrite{store, payload, ledger_refs, status}`, `MemoryQuery{store, key, filters}`, `RetractionEvent`, `ConsolidationProposal{proposition, criteria_report}`, `CascadeRecord`. Schema: file 20.

## 9. Limitations
* Exact subtraction requires conjugate/sufficient-statistics forms; neural parameters trained from retracted data cannot be unlearned exactly (mitigation: retrain-from-checkpoint at scheduled intervals, data-lineage tracked).
* Provenance memory assumes some stationarity within the forgetting window.
