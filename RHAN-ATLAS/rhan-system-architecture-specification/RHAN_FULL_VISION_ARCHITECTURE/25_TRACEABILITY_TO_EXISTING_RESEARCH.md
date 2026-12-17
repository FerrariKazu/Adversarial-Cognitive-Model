# 25 — Traceability to Existing Research

The research history is treated as **evidence about design decisions**, not as an immutable specification. Historical artefacts are read-only and are not modified by this dossier.

## 1. Finding → decision matrix

| Source | Finding (as recorded) | Interpretation | Architectural decision | Dossier location |
|--------|----------------------|----------------|------------------------|------------------|
| **Stage 1C** | Minimal dependence-aware RHAN 89.33% vs mean-feature LR 91.00%; −1.67 pp, 95% CI [−4.33, +0.67]; mechanically verified properties did not give an advantage | Evidence-aware mechanisms are not necessarily useful reasoning; negative evaluation stands unchanged | Mandatory mean-feature/DeepSets baseline in every stage; beat-the-baseline gate; non-inferiority framing for recognition (P1); no superiority presumption | 06 §11; 17 §1; 24 |
| **Evidence-system V1/V2** | Relation-aware processing, recurrent state, graphs, DeepSets, aggregation compared; sophistication did not reliably help; recurrence/graph passing sometimes hurt generalisation; explicit conflict representations didn't necessarily improve decisions; exact-duplicate invariance could be structural | Complexity ≠ intelligence; structure can be enforced exactly | Evidence heads isolated from cross-item access; relations handled in ERP; recurrence confined to PWM (entity dynamics) not evidence integration; conflict gets different downstream consequence (sufficiency) and is tested for decision benefit; canonicalisation structural | 06 §2; 10 §6; 05 §3 |
| **V3 (Grounded Evidence Learning)** | Belief-state supervision improved reference-posterior prediction, esp. with limited evidence; learned models still left duplicate-induced changes, untrusted influence, poor shared-source representation, unreliable complementarity, no guaranteed calibration; invalid statistical/mathematical claims were corrected | Belief supervision useful but insufficient | $\mathcal L_{\mathrm{belief}}$/$\mathcal L_{\mathrm{traj}}$ adopted; structural guarantees never delegated to losses; calibration post-hoc and measured; statistical validity notes carried forward (18 §6) | 18 §2.3–2.4, §6; 17 §1 |
| **V3.1** | Canonicalisation → bitwise invariance; verified-untrusted gating → bitwise under validated assumptions; provenance grouping improved reference posterior; K=2 mixture not justified; recommended `canon_gate_group` | Simpler structural pipeline is best on synthetic | Adopt canonicalisation, conditional gate with certificate, provenance grouping (generalised to a partition posterior); **reject K=2 mixture**; keep complexity out of the aggregator (δ behind gate) | 05; 06 §4–6; 07 §3,§7 |
| **V3.1 caveat** | Provenance grouping depends on information explicit in the synthetic generator; real-vision equivalence not established | Transfer unproven | Relations from acquisition-valid forensic/metadata features; unknown ⇒ conservative priors; empirical-Bayes dependence from labelled episodes; claim cap C2 for real images until validated | 07 §3–4; 05 §5; 24 §1 |
| **Stage 1D condition** | 5 clean same-target views + exact duplicate + near duplicate + one reference-confusing observation; 500 sequences, 4,000 original images; conditional pending preregistration amendment | Real-image test-bed with constructed redundancy | Used as development/constructed supervision (`DEVELOPMENT_CONDITIONAL`); natural vs perturbed reference-confusing tagged separately; not confirmatory | 17 §4; 09 §4.2; 24 §1 |
| **M2 lesson** | Reference-model mistakes are not objective reliability labels | A model's error does not define an observation's reliability | Reliability targets defined independently (quality via known degradations, informativeness via teacher information gain, trust via source statistics) | 06 §3; 09 §4; 18 §2.7 |
| **Overall** | Need computationally grounded understanding of evidence, not a network emitting evidence-related numbers; avoid components with undefined semantics or unsupervised behaviour | — | Every learned output has defined semantics and target (18 §5); components lacking supervision are not admitted | 01; 06; 18 |

## 2. Preserved vs. rejected vs. unresolved

| Status | Item |
|--------|------|
| **Preserved** | Exact-duplicate canonicalisation; conditional verified-untrusted gate; provenance-aware grouping (generalised); belief-state supervision; DeepSets as baseline; negative Stage 1C evaluation; separation of natural/perturbed reference-confusing observations |
| **Rejected** | K=2 shared-latent mixture; equating architectural complexity with evidence reasoning; using reference-model mistakes as reliability labels; using embedding similarity to infer dependence; recurrent/graph state as the evidence integrator |
| **Retained as candidates under gate** | Recurrent state (PWM only; promise noted but not universal); cluster-aware residual $\delta_\theta$; complementarity term $\chi_\theta$ |
| **Unresolved (explicitly)** | Natural misleading-source labels for real images; real-vision equivalents of explicit provenance; M2 preregistration amendment approval; transfer of synthetic mechanisms to real vision |

## 3. Traceability of RHAN vision elements to sections

| Vision element (prompt §2) | Realised in |
|----------------------------|-------------|
| Reliable Adaptive Visual Perception | 02, 03, 04, 24 P-series |
| Evidence provenance | 05, 07, 21 |
| Dependence-aware integration | 06 §6, 07 §3–4 |
| Redundancy recognition | 05 §3–4, 06 §7 |
| Complementary integration | 06 §7, 07 §5 |
| Contradiction detection | 10 |
| Belief revision | 08 |
| Uncertainty propagation | 09 |
| Object-centric scene representations | 04 |
| Temporal reasoning | 08 §6, 11 |
| Predictive world modelling | 11 |
| Active evidence acquisition | 12 |
| Adaptive computation | 13 |
| Causal/counterfactual reasoning | 14 |
| Multimodal evidence integration | 03 |
| Continual knowledge refinement | 15 |

## 4. Research-boundary compliance checklist

| Boundary | Status in this dossier |
|----------|------------------------|
| Do not modify historical artefacts | Compliant (none referenced for modification) |
| No exposed test sets for new confirmatory claims | Compliant: locked splits fixed before any stage; one confirmatory run per claim |
| Stage 1D M2 pilot not confirmatory | Compliant: `DEVELOPMENT_CONDITIONAL`, cap C2 |
| Synthetic mechanisms not assumed to transfer | Compliant: claim cap + validation requirements |
| CO3D as foundation with missing labels identified | Compliant: 17 §4 lists absent supervision (independent-source labels, natural misleading labels, object dynamics, depth, counterfactual truth) |
| No silent authorisation of restricted experiments | Compliant: `REQUIRES_AUTHORISATION` flags (new data, annotation, dynamic data, new locked-test claims) |
