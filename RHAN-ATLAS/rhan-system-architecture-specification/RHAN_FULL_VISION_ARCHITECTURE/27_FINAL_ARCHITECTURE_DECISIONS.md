# 27 — Final Architecture Decisions

Decision records (ADR-style). Each decision is **final for architecture baseline 1.0**. Changes require a documented architecture change request (file 26 §5).

| ID | Decision | Rationale | Alternatives rejected | Evidence basis |
|----|----------|-----------|-----------------------|----------------|
| **D01** | One architecture: *Ledger-Grounded Entity Belief Machine* (RHAN-Core), nine subsystems + memory/audit substrate | Coherent computational purpose per component | Monolithic network; multiple competing proposals | Vision; V1/V2 |
| **D02** | Beliefs are *derived* from an append-only evidence ledger (truth maintenance) | Traceability, retraction, safe continual learning | Belief as primary stored state | Audit requirements |
| **D03** | Exact identity by content hash canonicalisation, performed before neural computation | Exact invariance by construction | Learned duplicate handling | V3.1 bitwise results |
| **D04** | Seven relation types with distinct epistemic modes; similarity is diagnostic only | Avoid conflating similarity, identity, dependence | Single similarity-based relation | V3.1 caveat; 05 |
| **D05** | Dependence via latent source-cluster partition with empirical-Bayes strength; combination $\psi_c=\sum\tilde\ell/(1+(n_c-1)\rho_c)$ | Principled $n_{\mathrm{eff}}$; real-data grounding via error correlation | Pairwise attention discounting; K=2 mixture | V3.1 (grouping helped; mixture not justified) |
| **D06** | Acquisition-valid forensic/metadata features for relation inference (no semantic embedding similarity) | Same object ≠ same source | Embedding-based clustering | 07 §3 |
| **D07** | Overlap (diagnostic/sufficiency) is separate from dependence (changes likelihood) | Bayesian correctness: marginal redundancy ≠ error dependence | Treat overlap as discount | 06 §7 |
| **D08** | Reliability = quality, informativeness, trust (three axes, separate targets); confidence never a reliability proxy | Distinguish clear-uninformative, degraded-informative, misleading | Scalar reliability | M2 lesson |
| **D09** | Regime mixture $\{\mathsf R,\mathsf D,\mathsf M,\mathsf U\}$ for evidence likelihood | Semantic meaning for every output | Opaque reliability weights | V3 |
| **D10** | Verified-untrusted gate only with a certificate of preconditions; else soft discount | Mathematical validity | Always-on gating | V3.1 |
| **D11** | Support and opposing log-evidence stored separately; accounting via leave-out recomputation / Shapley | Evidence accounting; no attention explanations | Attention-based attribution | Vision §8 |
| **D12** | Evidence heads isolated from cross-item information; cross-item coupling only via relation graph | Prevents hidden dependence handling; auditable | Recurrent/graph evidence integration | V1/V2 |
| **D13** | Order-invariant evidence posterior (static) + order-sensitive filter (dynamic) with explicit `order_semantics` flag | Distinguish set vs temporal inference | Single recurrent state for all | Vision §11 |
| **D14** | Structured belief state with Dirichlet/Beta/Gaussian posteriors, propositions, branches, conflicts, questions, assumptions | Participates in inference; auditable | Probability vector + dictionary | Vision §10 |
| **D15** | Conflicts via Bayes-factor κ, competing explanations, branch preservation, no averaging | Contradiction as information | Averaging / generic conflict feature | V1/V2 |
| **D16** | Entity table with slot proposals + probabilistic association (Sinkhorn + CRP new-entity) + geometry | Persistence and identity uncertainty | Detection+hard tracking; dense scene-graph transformers | Vision §7 |
| **D17** | PWM: per-entity RSSM + sparse relational messages in latent slot space; epistemic tags; predictions never enter the ledger | Predict scene changes, not pixels; anti-circularity | Next-frame predictor | Vision §12 |
| **D18** | Viewpoint dynamics (CO3D) first; object dynamics and causality validated in simulation | Honest about data | Claim dynamics from static data | CO3D limits |
| **D19** | VOI = expected decision improvement − cost − risk; amortised policy distilled from MC-VOI; hard safety constraints | Decision-theoretic active perception | Entropy-only acquisition | Vision §13 |
| **D20** | Compute tiers T0–T3 with controller maximising importance-weighted gain minus priced cost; mandatory ops fixed | Adaptive computation with guarantees | Uniform compute | Vision §14 |
| **D21** | Counterfactual families E/P/W with identifiability tags; W only under assumptions; refusal on L0 | Avoid fake causality | Attention as explanation | Vision §15 |
| **D22** | Five memories; ledger-derived semantic memory with independence-based consolidation and quarantine | Prevent permanent error | Direct write of beliefs | Vision §16 |
| **D23** | Decision gate requires confidence **and** sufficiency, with risk profiles from calibration/risk control | Confidence ≠ sufficiency | Threshold on max probability | Vision §17 |
| **D24** | Structure is never trained; learned parts are gated vs baselines; fallback always exists | Lessons from Stage 1C, V1/V2, V3 | Joint end-to-end training of everything | History |
| **D25** | Belief-state supervision with explicit target provenance (exact / teacher-relative / label / constructed) | V3 useful but insufficient | Labels only | V3 |
| **D26** | Gradient firewalls between relation, evidence, association, world model, policies, calibrators | Prevent semantic leakage (relations tuned for classification) | Full backprop | 18 §4 |
| **D27** | Calibration post-hoc + conformal/risk control, validated under the acquisition policy | Honest uncertainty | Calibration by regularisation alone | V3 |
| **D28** | Explanations are trace-derived with entailment verification and citations | Computation ≠ narrative | Free-form post-hoc explanations | Vision §23 |
| **D29** | Late evidence fusion with early geometric alignment; Modality Onboarding Protocol | Preserve modality identity & provenance | Early concatenation; LLM-centred fusion | Vision §5 |
| **D30** | Claims hierarchy C0–C5 and capability manifest at runtime | Honest reporting | Implicit claims | Vision §27 |
| **D31** | Initial configuration: ViT-S/14 frozen + LoRA, 384-d tokens, ≤ 8 entities, RGB, CO3D-derived | Practical, 24 GB | Large-scale first | Vision §25 |
| **D32** | Mandatory DeepSets/mean-feature baseline in every evaluation | Stage 1C lesson | Baseline-free claims | Stage 1C |

## Decision interaction check (consistency matrix)

| Pair | Interaction | Consistent? |
|------|-------------|-------------|
| D03 × D05 | Exact duplicates removed before cluster formula; near-duplicates handled by $\rho<1$ | ✔ (no double handling) |
| D05 × D07 | Dependence changes likelihood; overlap does not | ✔ (explicit) |
| D10 × D09 | Gate = regime $\mathsf U$ with probability 1 only when certified | ✔ |
| D12 × D13 | Heads see own tokens; set aggregation gives invariance | ✔ |
| D13 × D17 | Dynamic entities use filter; static use identity transition | ✔ |
| D17 × D11 | Predicted cells never evidence ⇒ accounting only over observations | ✔ |
| D19 × D05 | VOI uses ELA/BSM revision incl. dependence ⇒ independent sources preferred | ✔ |
| D22 × D02 | Semantic memory derived from ledger ⇒ retraction cascades | ✔ |
| D23 × D15 | Open conflict blocks ACT | ✔ |
| D26 × D25 | Belief supervision doesn't flow into relation heads | ✔ |

## Sign-off criteria for architecture baseline 1.0
1. All 28 documents present with manifest hashes verified.
2. No component in the dossier lacks: purpose, interface, mathematics, training target (or declared structural), acceptance criterion.
3. Claim-level register initialised at C0 except inherited synthetic results.
4. Governance constraints (file 01 §7, file 25 §4) reviewed.
