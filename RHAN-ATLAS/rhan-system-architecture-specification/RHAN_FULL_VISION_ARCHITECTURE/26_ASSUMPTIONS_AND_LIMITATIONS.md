# 26 — Assumptions and Limitations

## 1. Explicit design assumptions

Each assumption has an id, the selected implementation, the consequence if false, and the monitoring signal.

| ID | Assumption | Selected handling | If false | Monitor |
|----|-----------|-------------------|----------|---------|
| **A1** | Clusters of evidence items are conditionally independent given the proposition value | Cluster-level additive combination; residual $\delta_\theta$; mismatch audit | Over/under-confidence | `OVERLAP_DEPENDENCE_MISMATCH`, NLL per cluster-size |
| **A2** | Within-cluster errors are approximately equicorrelated | $n_{\mathrm{eff}}$ formula with empirical-Bayes $\rho$ | Miscalibrated discount | held-out NLL vs. $\rho$ sweeps |
| **A3** | Acquisition-valid forensic/metadata features carry information about shared source | Pair head | Relations fall to type prior (conservative) | relation ECE |
| **A4** | A frozen self-supervised backbone provides adequate features | Adapters + $\sigma$ | Domain failure | epistemic/OOD monitor; continual-learning adapters |
| **A5** | Source reliability is approximately stationary within a window | Windowed Beta posteriors | Stale trust | drift tests on source error |
| **A6** | Static entities have identity dynamics | Dynamics classifier with conservative default (ORDERED when uncertain) | Missed changes | surprise AUC, change-point alarms |
| **A7** | Label/teacher posteriors approximate truth well enough for belief supervision | Teacher ensemble; `TEACHER_RELATIVE` labelling | Teacher biases leak | teacher–label agreement; hold-out audits |
| **A8** | Evidence simulator generalises to candidate acquisitions | Realised-vs-predicted gain monitor | Spurious VOI | gain ratio |
| **A9** | Exchangeability between calibration data and deployment for conformal guarantees | Drift monitor; `UNVALIDATED_UNDER_SHIFT` flag | Coverage lost | rolling coverage |
| **A10** | Unknown provenance ⇒ over-estimate dependence is the safe error | Conservative priors | Excess caution (loses evidence) | efficiency loss measured; sufficiency impact |
| **A11** | A taxonomy exists for category propositions; OPEN class captures the unknown | Hierarchical Dirichlet + OPEN | Novel concepts misfiled | open-set AUROC |
| **A12** | Utility specifications are provided by deployers | Risk profiles defaults | Wrong stakes | human review of profiles |

## 2. Capability limits (honest list)

1. **Real-image provenance:** Without metadata or forensic traces, source relations are *estimated*, not known; sufficiency scores are penalised accordingly. The system will abstain more often in such settings.
2. **Verified-untrusted gating** is effectively dormant outside controlled or signed-provenance contexts.
3. **Object dynamics** cannot be learned from CO3D; real-world dynamic claims are unavailable until authorised data are used (`REQUIRES_AUTHORISATION`).
4. **Counterfactuals (family W)** are valid only under stated identifiability; for observational unlabelled data the answer is `UNIDENTIFIED` or heavily qualified `ASSUMED_L1`.
5. **Complementarity and overlap** are model-relative (teacher-relative); there is no ground truth on real data.
6. **Open-set calibration** (OPEN class) is the least mature calibration problem.
7. **Hidden confounders** cannot be detected from observation alone.
8. **Neural opacity:** the audit trace explains what was computed, not the internal features of neural heads.
9. **Scalability:** the relation graph is $O(n^2)$ beyond 64 items without sparsification; very dense multi-entity scenes exceed the validated design.
10. **Non-myopic active perception** beyond two steps is not validated.
11. **Hash identity** under-detects re-encoded duplicates (documented, conservative).
12. **Selection effects:** RHAN-requested observations are not i.i.d.; calibration under the policy is required and is the only valid regime.
13. **Synthetic transfer:** performance on synthetic generators says nothing about real images unless re-validated.
14. **Backbone dependence:** representational blind spots of the backbone propagate to all subsystems.

## 3. Risk register

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|-----------|
| Learned relation heads fail to transfer to real images | Medium–High | Medium | Conservative fallback; empirical-Bayes type priors; gated; CON supervision |
| Aggregation components don't beat DeepSets | Medium | Low | Structural wrapper still valuable; fallback to baseline; honest reporting |
| World model fails to add value on CO3D (static) | High (expected) | Low | Static shortcut; value realised in dynamic/sim domains; viewpoint prediction used by VCC |
| VOI simulator spurious | Medium | Medium | Validity monitor; heuristic fallback |
| Integration complexity | High | High | Contract tests; graceful-degradation switches; milestone gating |
| Over-claiming | Medium | High | Claim register; manifest; independent reviewer |
| Data authorisation delays | Medium | Medium | Simulation-first for dynamic/causal; depth derived from CO3D |
| Compute cost | Medium | Medium | Tiers; FR config modest (≈80M trainable) |

## 4. Fallback behaviours (summary)

| Component fails gate | Fallback |
|----------------------|----------|
| Pair/strength heads | Deterministic relations + conservative type priors |
| Aggregator $\delta,\chi$ | $\delta\equiv0$, $\chi\equiv0$ (cluster formula only) |
| Cluster-aware ELA overall | DeepSets over canonical items with structural wrapper |
| Reliability heads | Trust from provenance memory only; flat informativeness |
| Conflict explanation heads | κ only; no explanation weights; branches retained; stricter sufficiency |
| PWM | Identity transition for static; no prediction |
| VCC policy | Heuristic acquisition (uncertainty-greedy, farthest view); fixed tier |
| Calibrators | Temperature scaling only; conservative thresholds |

## 5. What would change the architecture

The design is committed, but the following **observed outcomes** (not speculative proposals) would trigger a *documented architecture change request*:

1. The beat-the-baseline gate fails for the cluster-aware aggregator on *both* synthetic and constructed real data after tuning ⇒ remove the learned residuals, keep the structural wrapper.
2. Empirical error correlations on labelled episodes show no dependence structure by acquisition type ⇒ simplify the partition model to metadata-only clusters.
3. Dynamic-data validation shows the RSSM entity model is dominated by a simple baseline ⇒ replace the transition with the better baseline *behind the same PWM interface*.

Interfaces are designed so these substitutions do not alter other subsystems.
