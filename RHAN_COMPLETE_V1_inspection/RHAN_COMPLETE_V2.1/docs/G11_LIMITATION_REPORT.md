# G11 limitation report — open-set rejection of unseen parts (2.x research preview)

Status: **documented limitation shipped in the 2.x preview.** Thresholds remain **proposed, not approved**. No threshold was changed and no development episode was retuned.

## 1. What G11 judges

G11 is the V2 extension gate for stage S10 (D-060). It judges the combined unfamiliarity rule against the V1 acceptance rule on held-out categories of the same dataset:

| Criterion | Direction | Proposed threshold (unapproved) | Meaning |
|---|---|---|---|
| `ood_accept_rate_combined` | `<=` | 0.30 | share of novel-category rows still ACCEPTed with the added rule |
| `ood_accept_reduction_vs_v1` | `>=` | 0.30 | paired drop in novel-category acceptance relative to V1 |
| `id_coverage_loss_vs_v1` | `<=` | 0.25 | paired loss of known-class coverage caused by the added rule |
| `id_accepted_risk_combined` | `<=` | 0.10 | accepted-and-wrong share among accepted known rows |

The proposed values are in `configs/prereg/gate_thresholds_v3_ext.json` (dated 2026-12-16) and bind only if the owner freezes them. They are not approved.

## 2. What is known (development-scope observations, not evidence)

- **Tests so far are synthetic Gaussians and the smoke fixture only.** On the smoke fixture, the leave-class-out threshold was costly: known-class coverage fell from 0.78 to 0.36 (D-060). The cost/benefit on CO3D is unknown until S10 runs on real data.
- **Novelty means held-out categories of the same dataset**, not a defect, a part from another domain, or an unfamiliar configuration of familiar concepts. The scorers are fitted on TRAIN and referenced on CALIB; novelty is absent from the class space and from every split.
- **A prior development observation** (real 30+8 category run, V1 rules): the in-distribution conformal threshold accepted 99.9% of in-distribution rows (the model's own error rate was already below the target alpha) and therefore accepted about 83% of novel-category rows; the target-coverage rule accepted about 10% of novel rows. This shows the trade-off between known-object coverage and novel rejection is the central difficulty (D-060 and earlier development notes).
- Three different situations are currently conflated by an unfamiliarity score: an **unfamiliar object**, an **unfamiliar appearance of a known object**, and an **unfamiliar combination of familiar concepts**. A detector that treats them as equivalent may reject things RHAN should understand. Separating them is part of the G11 redesign and connects to the G12 distinction between composition and new concepts.

## 3. Decision for 2.x

- **Ship G11 as a documented limitation**; the failures stay visible in the scorecard. Do not present the proposed thresholds as approved.
- **Redesign later.** The redesign direction is: distinguish novelty detection (does this fit existing knowledge?), concept acquisition (build a new concept from a few observations) and concept memory (retain and reuse it across sessions). These are related but need separate evaluations.
- **Sequence:** do not block the 2.x preview or G12 on the redesign. Revisit the novelty detector alongside concept memory and few-shot acquisition after G12 establishes what the current object-centric representation can and cannot compose.
- Until then, an unfamiliar verdict is never evidence, and no threshold is frozen for G11.
