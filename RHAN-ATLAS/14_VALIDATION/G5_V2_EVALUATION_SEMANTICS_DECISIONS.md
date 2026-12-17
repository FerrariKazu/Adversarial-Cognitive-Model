# G5-v2 Evaluation Semantics — Owner Decision Record (Stage 2)

**Status:** DECISION PACKAGE — **nothing frozen** · **G5 NOT RUN** · **ADR-016 PROPOSED** ·
**Contract `g5-eval-v2`: DRAFT** · **G4 FAIL** · **U-01 OPEN** · **Wave 4 BLOCKED** ·
**Date:** 2026-11-27
**Predecessors:** `WAVE_03_G5_V2_EVALUATION.md` (`g5-eval-v2` DRAFT),
`WAVE_03_G5_V2_INDEPENDENT_AUDIT.md` §5, `16_ARCHITECTURE_DECISIONS/ADR_016_G5_SCOPE_RECONCILIATION.md`
**Reference implementation:** `rhan_atlas/evaluation/ap_conventions.py`, `acceptance.py`, `power.py`
(all explicitly non-normative)
**Reference tests:** `tests/test_rhan_atlas_g5_v2_semantics_reference.py` (25 tests, all pass)

This document resolves **nothing on the owner's behalf**. For every ambiguity flagged by the
independent audit it records what the code currently does, what the contract currently says, the
available conventions, their measured consequences, a recommendation, the approval that would be
required, and the reference tests that would have to exist before the convention is frozen.

The conventions are numbered **S-01…S-11**. As drafted they were candidate owner decisions. They
have since been decided by the owner in `G5_OWNER_DECISION_RECORD_2026-11-28.md`; this document is
retained as the pre-decision proposal and evidence record. Two decisions differ from the
recommendation text below: **S-04** approves the tied-threshold principle with confidence-ordered
group matching and explicitly does **not** approve the proposed IoU-first sort, and **S-06** is
revised to a fail-closed output contract consistent with S-03 and S-05. `g5-eval-v2` still does not
become normative until the decisions are transcribed into the contract and a frozen preregistration
artifact.

---

## 0. Baseline verified before this stage

| Item | Verified value |
|---|---|
| Git HEAD | `92dc07ca5a14993d859e70ef0afd55b3624b8e35` |
| Working tree | 55 changed/untracked paths; pre-existing, none created by this stage beyond the files listed in the execution report |
| Manifest | `RHAN-ATLAS/MANIFEST.sha256`, **242 entries**; `sha256sum -c` reports **2 mismatches** (`CONSISTENCY_REPORT.md`, `MASTER_SPECIFICATION.md`) from pre-existing edits. Regenerated and re-verified at the end of this stage. |
| Acceptance matrix | `14_VALIDATION/ACCEPTANCE_MATRIX.md` v1.5 (G3 PASS, G4 FAIL, G5 NOT RUN) |
| ADR-016 | PROPOSED — partially approved (D-02…D-09, D-12, D-13, D-15 approved; D-01, D-10, D-11, D-14 pending) |
| G5-v2 contract | DRAFT (`g5-eval-v2`), 9 audit corrections applied |
| Latest raw evaluation reports | `g4_flrbpf_kl_report_after_c1c.json` (G4 FAIL), `g4_after_c1c_batch0…7.json`; no G5 report exists |
| Historical exposure | **1,019 distinct CO3D sequences / 8,545 unique frames** across Stage 1B (100/767), Stage 1C (499/3,866 members; test 100/522 accessed) and the Stage 1D pilot (500/4,000). Test-partition-only exposure is 120 sequences / 649 frames. See `G5_HOLDOUT_EXPOSURE_AUDIT.md` and `G5_HOLDOUT_EXPOSURE_LEDGER.json`. |
| Local supervision | apple/bottle images only (`data/co3d/stage1b_images`, 767 frames, no annotations); banana images + CO3D annotations locally, **no masks** anywhere |

The measured illustrations below come from one synthetic fixture: 3 categories
(apple 10 sequences, bottle 5, cup 2), 4 frames per sequence, one ground-truth box per frame,
94 emitted candidates, 68 ground-truth boxes, plus one ground-truth-free sequence that emits one
prediction. Seed 5, `numpy` default RNG. **Synthetic only — not G5 evidence.** Every number can be
reproduced with the reference tests, and the fixture is not a proxy for CO3D.

---

## 1. S-01 — AP integration convention

**Current implementation behaviour.** `rhan_atlas/evaluation/detection.py:203-272` (`ap50`) sorts
predictions by score descending (index tie-break), maximises precision right-to-left, and integrates
`Σ (Δrecall × interpolated precision)` starting from recall 0. This is the VOC 2010+ **all-point**
convention. `rhan_atlas/evaluation/ap_conventions.py::ap_all_point` reproduces it to machine
precision (`test_all_point_reference_matches_frozen_evaluator_*`).

**Current contract wording.** `g5-eval-v2` §3.2 names "AP50" and an IoU threshold; §4.7 fixes ECE
binning but no document names an AP integration convention. ADR-016 D-2a likewise says only
"AP50". Audit §1.1 flagged this as a contract gap.

**Available alternatives.**

| Convention | Definition | Property |
|---|---|---|
| All-point (VOC 2010+) | Area under the precision envelope over observed recall steps | Uses only observed operating points; standard for single-IoU detection reporting |
| Eleven-point (VOC 2007) | Mean precision at recall 0.0, 0.1, …, 1.0 | Coarse fixed grid; systematically optimistic on steep curves |
| 101-point (COCO-style) | Mean precision at recall 0.00, 0.01, …, 1.00 | Fixed grid; comparable to COCO tooling at a single IoU |

**Measured consequences (synthetic fixture).** All-point 0.4633; eleven-point 0.4740 (+0.0107);
101-point 0.4659 (+0.0026). The eleven-point convention is 1.1 pp more optimistic than all-point
here — one ninth of the approved margin M = +0.10. The bias is not guaranteed to cancel in
ΔAP50 because it is a non-linear function of the curve shape, and it changes the meaning of any
comparison to the aspirational absolute AP50 ≥ 0.70 source target.

**Recommendation (not approved).** Adopt **all-point interpolated AP** as primary, named
explicitly as "VOC 2010+ all-point interpolation, no fixed recall grid", applied identically to the
candidate and the comparator, with the implementation code hash recorded in the preregistration.
Report eleven-point and 101-point as diagnostics only. Reproducibility: the project's own code
removes dependence on a third-party library version, but a cross-check against an external
implementation is still required before freeze (see reference tests).

**Required owner approval.** S-01. On approval, ADR-016 D-2a gains an "AP integration convention"
clause and `g5-eval-v2` §3.2 names it.

**Independent reference tests.** Present: all-point equals the frozen evaluator on single- and
multi-category fixtures; eleven-point and 101-point differ from all-point on a hand-computed case.
Still required before freeze: a cross-check of the all-point value against an independent
third-party implementation (VOCdevkit or `pycocotools`) on a fixed fixture; neither is installed in
this environment, so that cross-check is an external dependency, not a completed check.

---

## 2. S-02 — AP aggregation and the estimand

**Current implementation behaviour.** Two different statistics exist and are not reconciled:

- `ap50` (`detection.py:203-272`) pools every frame into one precision-recall curve per category,
  then macro-averages over categories present in ground truth. This is the pooled statistic.
- `sequence_ap50` (`detection.py:274-289`) returns one AP per sequence, and
  `paired_sequence_bootstrap` (`bootstrap.py:14`) resamples those per-sequence values. `g5-eval-v2`
  §3.6 names the sequence as the sampling unit and computes Δ per sequence.

The point estimate in the contract (§3.2, "Δ = AP50_candidate − AP50_comparator on the held-out
population") therefore names a **pooled** quantity, while the interval named in §3.6 is computed on
a **mean of per-sequence** quantity. They are not the same estimand.

**Current contract wording.** §3.2 (metric/direction), §3.6 (sequence unit, paired bootstrap),
§4.10 (per-sequence then unweighted mean). No document says whether the gate statistic is pooled AP,
the mean of per-sequence AP, or a category-balanced mean. Audit §1.5 and §4.3 flagged macro/micro
and weighting; they did not flag the pooled-versus-sequence-mean split, which is larger.

**Available alternatives.**

1. **Pooled category-macro AP** (current `ap50`): all frames, one curve per category, macro over
   categories present in GT.
2. **Unweighted mean over sequences** (implicit in the bootstrap): each sequence counts once.
3. **Category-balanced macro of per-sequence means**: mean within category over that category's
   sequences, then unweighted mean over categories.
4. **Micro/global pooled AP**: one curve over all categories.
5. Per-category AP50 reported alongside any aggregate.

**Measured consequences (same fixture).**

| Statistic | Value |
|---|---|
| Pooled category-macro AP (current `ap50`) | 0.4633 |
| Mean over sequences, GT-free sequence excluded | 0.6612 |
| Mean over sequences, GT-free sequence included (scored 0.0) | 0.6245 |
| Category-balanced macro of per-sequence means | 0.5403 |
| Micro/global pooled AP | 0.6009 |

The spread between the pooled statistic and the sequence mean is **0.198 AP50 — almost exactly twice
the approved margin M = +0.10**. On this fixture the choice of estimand alone can decide
pass/fail, and the reported interval (built from per-sequence values) would not describe the
reported point estimate. Per-category values differ widely (apple 0.7884, bottle 0.4140,
cup 0.1875), so the three-category CO3D development domain is not a case where aggregation is a
formality.

A second, domain-specific consequence: on a single-object frame (one GT, one candidate set) AP50
reduces to a step function of the rank at which the true positive appears. Per-sequence AP is then
close to a recall-among-emitted statistic, not a smooth localization curve. This must be stated in
the G5 report so AP50 on this domain is not over-read.

**Recommendation (not approved).** Primary estimand = **category-balanced macro of per-sequence
AP50** (alternative 3), because it (a) matches the sequence-level paired bootstrap, (b) prevents a
category with many sequences from dominating, (c) prevents the largest category from dominating
through micro pooling, and (d) makes every resampling unit contribute exactly one value per
category. Mandatory secondary reporting: per-category AP50 and per-sequence AP50 distribution;
pooled and micro AP as clearly labelled diagnostics. `g5-eval-v2` must state that the gate statistic
is the category-balanced mean of per-sequence AP50 and that pooled AP is **not** the gate statistic.
The task's warning against unintentional dominance is satisfied by construction under this choice,
and the alternative reading (sequence mean with unequal category counts) must be an explicit owner
choice if preferred.

**Required owner approval.** S-02. This is the single most consequential convention in this
document: it changes the gate statistic by up to 0.20 AP50 on the illustrative fixture.

**Independent reference tests.** Present: pooled ≠ sequence mean; category-balanced mean is not the
pooled or plain sequence mean; macro ≠ micro under imbalance; micro dominated by the large category.
Still required before freeze: a worked hand calculation of the category-balanced estimand on a
recorded fixture, and confirmation that the bootstrap resamples the same quantity the point estimate
reports.

---

## 3. S-03 — Empty ground truth, empty sequences, empty populations

**Current implementation behaviour.** `ap50` returns **1.0** when there is no ground truth and no
prediction, and **0.0** when there is no ground truth but at least one prediction
(`detection.py:203-212`). `sequence_ap50` retains GT-free sequences under that convention
(`detection.py:274-289`). Categories with no GT are skipped in the macro average
(`detection.py:225-232`). An entirely empty population returns `0.0` from `ap50` (`if not aps`).

**Current contract wording.** Silent. `g5-eval-v2` §3.4 assumes mask-derived boxes exist per frame;
§3.6 does not state a GT-free or empty-population convention. Audit §1.5 flagged it.

**Available alternatives.**

| Policy | GT-free sequence, no predictions | GT-free sequence, with predictions | Category with zero GT | Empty population |
|---|---|---|---|---|
| Vacuous 1.0 (current) | 1.0 | 0.0 | skipped | 0.0 |
| Zero | 0.0 | 0.0 | 0.0 or skipped | 0.0 |
| Undefined / excluded | excluded | excluded | excluded from macro, reported | invalid (error) |
| Fail closed | error | error | error | error |

**Measured consequences (synthetic fixture).** One GT-free sequence moves the 19-sequence mean from
0.6612 to 0.6245 when it emits a prediction (scored 0.0), i.e. by 0.037 — comparable to a third of
the margin. Had it been silent it would have contributed 1.0 and *raised* the mean instead. The
sign of the bias therefore depends on whether the model emitted anything, which is exactly the
quantity under evaluation. A vacuous 1.0 credit for "no object and no detection" is not a
localization measurement.

**Recommendation (not approved).** Exclude GT-free sequences from the AP estimand (policy
"undefined/excluded"), report their count and identifiers, and require the preregistration to state
that the confirmatory population contains **zero** GT-free sequences, treating any occurrence as a
data-integrity failure rather than a score. Categories with no GT in the population are excluded
from the macro and reported; an entirely empty population is an evaluation error, not AP = 0.
Calibration is unaffected: GT-free sequences that emit candidates are legitimate false-positive
rows for calibration (see S-06), but they are not AP rows.

**Required owner approval.** S-03.

**Independent reference tests.** Present: all four policy values; the current evaluator reproduces
"vacuous 1.0"; sequence-level effect of a GT-free sequence in both directions. Still required:
a population-level test that the chosen policy raises (or excludes) rather than scoring.

---

## 4. S-04 — Deterministic tie-breaking

**Current implementation behaviour.** Matching pairs are sorted by
`(−IoU, −score, prediction index, ground-truth index)` (`detection.py:169-176`); the PR curve orders
by `(−score, index)` (`detection.py:238`). Both are deterministic **given the caller's ordering**,
but AP changes if the caller reorders predictions with equal scores.

**Current contract wording.** No tie-breaking rule is stated anywhere. Audit §1.2 and §1.5 flagged
it.

**Available alternatives.**

1. Index tie-break (current). Deterministic per input order; not invariant to input order.
2. **Tied-threshold evaluation**: every exactly-equal confidence enters the curve as one threshold,
   so AP depends only on the multiset of (score, correctness) pairs.
3. Canonical-identifier tie-break (e.g. `candidate_id` string) instead of positional index.
4. Random or jittered tie-break. Rejected: it fabricates a ranking that the model did not produce.

**Measured consequences.** Hand-computed two-GT case with one TP and one FP at identical confidence:
AP = 0.500 when the TP happens to come first, AP = 0.250 when the FP comes first. That is a 0.25
AP50 swing produced purely by input order — 2.5× the margin — and it is reproducible in the
reference suite (`test_tied_scores_make_index_order_change_ap`). Under tied-threshold evaluation the
same population gives 0.250 in both orders (`test_tie_group_evaluation_is_permutation_invariant`).
At confirmatory scale, exact score ties are not hypothetical: with a 64-query head, quantised
scores and a small development domain, ties are common.

**Recommendation (not approved).** Tied-threshold evaluation for the precision-recall curve, plus
matching tie-break on `(IoU descending, score descending, canonical candidate_id ascending)` so that
matching does not depend on emission order either. This requires an implementation change to
`match_detections` and `ap50`, followed by re-running the full evaluator audit suite — it is **not**
done in this stage, because it changes frozen-evaluator behaviour and therefore needs the owner's
approval first. Until then the current behaviour is recorded as order-dependent.

**Required owner approval.** S-04.

**Independent reference tests.** Present: order-dependence of the current convention; permutation
invariance of the tied-group convention; identical-score group boundaries. Still required after any
implementation change: full re-run of the 33 independent audit tests plus a new invariance property
test over random permutations.

---

## 5. S-05 — Candidate-population semantics (calibration and AP)

**Current implementation behaviour.** `detection_calibration_labels`
(`detection_calibration.py:105-125`) and `evaluate_detection_calibration` (182-246) operate on
whatever candidate list the caller supplies. No filtering, no NMS, and no knowledge of how many
queries the head emits. `ap50` likewise ranks the supplied list. Selection therefore happens
upstream and is invisible to the evaluator.

**Current contract wording.** §3.3 says predictions are not pre-filtered by a confidence floor
before matching; §4.2 defines the binary target for "each candidate detection"; ADR-016 D-0a says
the full ranked list is used. No document states whether "candidate detection" means all 64 object
queries, a fixed top-k, or a thresholded subset. Audit §3.1 flagged the selection-bias risk.

**Available alternatives.**

1. **All 64 object queries per frame**, unfiltered, for AP and calibration.
2. Fixed top-k by score (e.g. k = 10).
3. Confidence-thresholded subset (e.g. score ≥ 0.5).
4. All queries for calibration, top-k for AP (two populations; comparability problem).

**Measured consequences.** A constructed population of 4 true positives at 0.95 and 60 false
positives at 0.30 has ECE ≈ 0.29 over all candidates and ECE = 0.05 after filtering at 0.5
(`test_confidence_filtering_improves_ece_by_construction`). Filtering removes exactly the
low-confidence region where miscalibration is measured, so it makes ECE look better by construction
— the ECE gate becomes a test of the filter, not of the model. AP50 rises for the same reason
(false positives are removed before ranking), and the prior-only comparator's Brier is only
comparable if the prior is applied to the identical population. A threshold chosen after inspecting
scores is a post-hoc selection that cannot be preregistered honestly.

**Recommendation (not approved).** All **64 emitted queries per frame**, no confidence threshold and
no NMS before either metric, for both candidate and comparator; record per-frame candidate count and
require it to equal 64 as a preregistered integrity check; report a high-confidence slice as a
labelled diagnostic only. Calibration then describes stated confidence over the full query set, and
AP50 over the same set. The non-conflation rule is preserved: calibration over emitted candidates
still says nothing about detection coverage; recall and `n_missed_gt` carry that.

**Required owner approval.** S-05. If the deployed head cannot emit all 64 queries for a held-out
frame (e.g. an internal top-k), that is a model-contract change and must be recorded, not absorbed
into the evaluator.

**Independent reference tests.** Present: calibration over all supplied candidates; filtered ECE is
optimistically biased; empty-prediction sequence policy. Still required: a full-frame fixture with
exactly 64 queries proving the emitted count is preserved end to end.

---

## 6. S-06 — Calibration empty-sequence, empty-GT and failure semantics

**Current implementation behaviour.** `_per_sequence_metrics`
(`detection_calibration.py:151-180`) **skips** sequences with no predictions (`if not sp: continue`),
and `evaluate_detection_calibration` (182-246) takes the unweighted mean over the remaining
sequences. A sequence with no GT for its category contributes only if it emitted candidates (they
become false positives). There is no inference-failure path: a missing or failed sequence simply
does not appear. Global metrics on an empty population return `nan` by design
(`if len(scores)`), which is honest but is not a gate value.

**Current contract wording.** §4.10 specifies per-sequence metrics then an unweighted mean; it does
not state what happens to a sequence with no emitted candidates, no valid GT, or an inference
failure. Audit §3.7 flagged the omission. The non-conflation rule (§4.5, §4.11) correctly forbids
fabricating rows for missed GT.

**Available alternatives.**

| Situation | Skip (current) | Contribute 0 | Aggregate undefined | Abort (fail closed) |
|---|---|---|---|---|
| Sequence emits no candidates | dropped silently | treated as perfect calibration | no ECE reported | evaluation stops |
| Sequence has no valid GT but emits candidates | included as FPs | included | included | — |
| Sequence has GT but no candidates | calibration undefined, recall loss | undefined | undefined | report as coverage loss |
| Inference failure / missing record | silently absent | — | — | evaluation stops |

**Measured consequences.** With per-sequence counts `[10, 10, 0]` and values `[0.30, 0.20, 0.00]`,
skip gives 0.250, "contribute 0" gives 0.0667, and undefined returns `None`
(`test_calibration_empty_sequence_policies_give_different_answers`). "Contribute 0" turns a missing
detection into a perfect calibration claim — the optimistic failure mode the audit warned about.
Silent skipping is the opposite problem: it hides that the model emitted nothing and shrinks the
bootstrap denominator, so the interval is computed over a population that differs from the one
reported.

**Recommendation (not approved).** Three separate rules:
(1) **Inference failure or missing sequence record** — hard failure: the evaluation aborts, the
failure is recorded, and no metric is reported for that run. No imputation.
(2) **Sequence emits no candidates** — calibration is undefined for that sequence; it is reported
with its identifier and count, excluded from the ECE mean, and the preregistration requires this
count to be zero in the confirmatory population (any occurrence is a reported deviation, never a
zero-ECE contribution).
(3) **Sequence has no valid GT but emits candidates** — included in calibration as false positives;
excluded from AP per S-03; reported in both places so the asymmetry is visible.
Global metrics on an empty population remain `nan` and are never converted to a pass.

**Required owner approval.** S-06.

**Independent reference tests.** Present: the three aggregation policies with different answers;
empty-population `nan`; missed-GT exclusion. Still required: an evaluation-level test that an
inference failure aborts and that a no-candidate sequence is reported rather than dropped.

---

## 7. S-07 — ECE acceptance: point estimate or upper confidence bound

**Current implementation behaviour.** Point estimate only: 15 equal-width bins, last bin inclusive,
count-weighted absolute accuracy–confidence gap (`detection_calibration.py:68-86`), aggregated as
the unweighted mean of per-sequence ECE (182-219). `binary_ece_bins` reports all 15 bins. No
uncertainty is attached to the gate. `rhan_atlas/evaluation/acceptance.py::ece_acceptance`
implements both readings side by side and freezes neither.

**Current contract wording.** §2 and §4.7: "ECE (15 bins) ≤ 0.05", matching ADR-016 D-0a and the
archived v0.4 §24 wording. `g5-eval-v2` §4.10 specifies sequence-level bootstrap for uncertainty but
does not say whether it applies to the ECE gate. Audit §5(3) flagged the choice.

**Available alternatives.**

1. **Point estimate** ≤ 0.05. Source-faithful; no sampling-error control.
2. **One-sided 95% upper bound** ≤ 0.05. A claim about the population ECE at 95% confidence; strictly
   harder; requires its own power calculation and probably more sequences than the AP50 gate.
3. **Two-tier**: point ≤ 0.05 as the gate plus upper bound ≤ 0.05 as a stricter confirmatory
   condition. Harder than the source target; must be an explicit tightening, never a silent one.

**Measured consequences.** On the synthetic fixture, point ECE 0.3629 and upper bound 0.4232 (both
fail; the bound is 6 pp wider). A constructed near-threshold case with per-sequence ECE
`[0.00, 0.02, 0.04, 0.06, 0.10]` has point 0.044 — a pass — and a bootstrap upper bound above 0.05
— a fail (`test_ece_point_can_pass_while_upper_bound_fails`). With ~20–60 sequences the bound is
expected to be roughly 0.5–1.5× the point value depending on spread, so choosing the bound converts
a borderline calibration result into a fail and lengthens the required sequence count. Choosing the
point estimate alone means a model whose true ECE is 0.08 can pass on a favourable draw.

**Recommendation (not approved).** Primary gate = **point estimate ≤ 0.05**, matching the source
target verbatim, with the one-sided 95% upper bound **mandatory in the report** and an explicit
"not demonstrated at 95%" flag whenever the bound exceeds 0.05. Rationale: the source requirement is
a point criterion, and silently converting it into a tighter one would change the gate without the
owner's decision. If the owner prefers the bound as the gate (S-07 option 2), that is a legitimate
choice, but it must be recorded as a deliberate tightening and the power plan must include the ECE
endpoint; the sample size is then the maximum over endpoints.

**Required owner approval.** S-07 (and, if option 2 or 3 is chosen, a recorded tightening of the
source target).

**Independent reference tests.** Present: point vs upper-bound divergence on a constructed
near-threshold case; all 15 bins reported; aggregation policies. Still required: a preregistered
bootstrap specification (resample sequences, recompute ECE per resample) and a test that the
reported bound uses that specification.

---

## 8. S-08 — Brier acceptance and the direction of ΔBrier

**Current implementation behaviour.** `binary_brier` = `mean((score − target)²)`
(`detection_calibration.py:88-94`); per-sequence model and prior Brier are both computed and
aggregated (`151-180`, `182-246`). `acceptance.py::brier_improvement` implements a paired
sequence-level decision with `delta_Brier = Brier_RHAN − Brier_prior`, two-sided and one-sided
variants, neither frozen. `g5-eval-v2` §4.9 requires a 95% interval "excluding zero", i.e. the
two-sided reading.

**Current contract wording.** §2 row 3: "Strictly better than prior-only reference (95% CI of
difference excluding zero)". ADR-016 D-0a adds that the prior-only baseline uses the same evaluation
population with the prior estimated without test leakage. The sign convention is not written down.

**Available alternatives.**

1. Point estimate `delta_Brier < 0`. Weakest; ignores sampling error.
2. **One-sided 95% upper bound < 0.** Matches the directional claim "better than prior-only"; 2× the
   type-I error of the two-sided reading in the irrelevant direction.
3. **Two-sided 95% interval entirely below zero** (current contract). Strictly harder than (2).

**Measured consequences.** On the fixture `delta_Brier = −0.0063` with a two-sided interval
`[−0.0917, +0.0870]`: the point estimate is better than prior-only, the interval is not, so the
gate fails under either interval rule and would pass only under the point rule — which the contract
already rejects. In a clean improvement case (`test_brier_one_sided_is_never_stricter_than_two_sided`)
both pass, and the one-sided upper bound is never smaller than the two-sided one. Because
`delta_Brier` is bounded and per-sequence, the two rules differ mainly near the boundary, which is
exactly where the gate operates.

**Recommendation (not approved).** Keep the **two-sided 95% interval entirely below zero** as the
primary gate, because it is the current written contract and changing it would be a relaxation that
requires the owner's explicit decision. Report the one-sided bound as a labelled diagnostic. State
the sign convention explicitly (`delta_Brier = Brier_RHAN − Brier_prior`, negative is better),
require the identical evaluation population and the identical per-sequence pairing for both terms,
and require the prior-estimation population hash in the preregistration so leakage is auditable.

**Required owner approval.** S-08 (confirmation of the two-sided rule and the sign convention; a
switch to the one-sided rule is a recorded relaxation).

**Independent reference tests.** Present: one-sided is never stricter; model-worse case fails;
per-sequence prior pairing. Still required: an end-to-end test that the prior value used at
evaluation is the one estimated on validation (hash comparison), not recomputed from the holdout.

---

## 9. S-09 — AP50 statistical interpretation

**Current implementation behaviour.** The contract records interpretation (a); `G5EvaluationResult`
(`result_serialization.py:44-45`) hard-codes `passed = ci_lower > margin_m` without naming the rule
in the record. Both interpretations are implemented side by side in
`acceptance.py::ap50_decision`, which requires the rule to be named.

**Current contract wording.** §3.2: pass requires the lower bound of the 95% paired bootstrap CI for
Δ to exceed M. §3.10 records this as interpretation (a) and says the owner may override before
freeze. M = +0.10 is owner-approved (D-02) but not frozen in a preregistration artifact.

**Available alternatives.**

| Rule | Pass condition | Scientific claim supported |
|---|---|---|
| A (current) | `LCB95(Δ) > M` | The improvement over the comparator is at least M at 95% confidence |
| B | `Δ̂ ≥ M` **and** `LCB95(Δ) > 0` | The improvement is distinguishable from zero, and the point estimate meets the practical margin |

**Measured consequences.** With Δ̂ = 0.118, LCB = 0.061 and M = 0.10, rule A fails and rule B passes
(`test_ap50_interpretations_disagree_on_a_marginal_result`). The power consequence is larger than the
decision consequence: rule A's planning gap is `Δ_true − M`, not `Δ_true`. For Δ_true = 0.20,
M = 0.10, sd = 0.30, α = 0.05, power = 0.80, rule A needs **56** paired sequences while a
margin-free design needs **14** at the same one-sided α (**18** if the test is two-sided)
(`test_margin_based_design_is_much_larger_than_margin_free_design`). Rule B is close to the
margin-free design. A pass under B is compatible with a true improvement below M; a pass under A
is not.

**Recommendation (not approved).** Rule **A**. It is the reading that makes the approved margin
load-bearing rather than decorative, it matches the v1 §7 principle that a component is not credited
from a point estimate without an uncertainty interval, and it is the conservative reading already
recorded in the draft. The implementation should record the rule in the serialized result (field
`ap50_acceptance_rule`) instead of hard-coding it, so a future rule change is visible rather than
silent.

**Required owner approval.** S-09.

**Independent reference tests.** Present: both rules on marginal and clear results; equality cases.
Still required: an end-to-end test that the serialized result carries the rule name and that an
unknown rule is rejected.

---

## 10. S-10 — Sample size, power and the planning inputs

**Current implementation behaviour.** No frozen sample size, no pilot, no power calculation.
`rhan_atlas/evaluation/power.py` now provides the arithmetic only (paired normal approximation,
margin-based design, achieved power, minimum detectable effect, clustering inflation, exclusion
inflation), all marked `frozen: False`.

**Current contract wording.** §3.8: no frozen sample size; the Forge ≈1,300 estimate is
REPORTED/UNVERIFIED and not adopted; ADR-014 planning discipline applies; the calculation must be
frozen before the confirmatory experiment. D-09 (approved) adopts that discipline; the numerical
inputs remain an owner decision.

**Required pilot quantities (instantiated for a continuous AP50 endpoint).**

| ADR-014 input | Instantiation for G5-v2 | Status |
|---|---|---|
| Sampling unit | source sequence (frames nested, not independent) | fixed |
| Endpoint | per-sequence category-balanced AP50, paired Δ | S-02 |
| Expected effect under the alternative | ΔAP50 on permitted development data | **not estimated** |
| Variance / dependence | **sd of paired per-sequence ΔAP50** (not discordance) | **not estimated** |
| Margin | M = +0.10 (D-02, approved; frozen only in preregistration) | approved, unfrozen |
| Significance level | α = 0.05, one-sided for rule A | owner decision S-09/S-10 |
| Target power | 0.80 (proposal) | owner decision |
| Test procedure | paired sequence bootstrap, 1,000 resamples (percentile) | draft |
| Allocation | equal category-balanced weighting; per-category sequence counts | S-02 |
| Clustering adjustment | design effect if categories are analysed as strata | owner decision |
| Exclusion rule | GT-free / no-candidate / failed sequences (S-03, S-06) | pending |
| Equation and version | `g5-paired-normal-approx-v1` | this stage |
| Pilot population | permitted development sequences only (never the holdout) | blocked B-04/B-10 |

A methodological correction is required: ADR-014's table lists **discordance**, which is a paired
*binary* input (McNemar). AP50 differences are continuous, so the planning input is the **standard
deviation of paired per-sequence differences** (with the sequence-level design effect), not
discordance. The Stage 1D McNemar table must not be reused, exactly as ADR-014 already says the
Forge value must not be adopted.

**Measured sensitivity (illustrative arithmetic, not a requirement).**

| Assumed true Δ | M | sd of paired Δ | Rule A sequences (1-sided α=.05, 80%) | Margin-free sequences |
|---|---|---|---|---|
| 0.20 | 0.10 | 0.20 | 25 | 8 |
| 0.20 | 0.10 | 0.30 | 56 | 18 |
| 0.20 | 0.10 | 0.40 | 99 | 32 |
| 0.30 | 0.10 | 0.30 | 14 | 8 |

Rule A is one-sided; the margin-free column is the two-sided arithmetic returned by
`paired_sequence_sample_size`. At matched one-sided α the margin-free requirement for
(Δ = 0.20, sd = 0.30) is 14, so the margin alone accounts for 56 − 14 = 42 sequences.

Sample size scales as `1/(Δ_true − M)²`; the reported ≈1,300 sequences is several orders of
magnitude away from every cell in this table, which reinforces that it is not a usable planning
input. With `apply_exclusions`, a 10% expected exclusion rate turns 56 analysable sequences into 63
constructed ones, and a design effect of 1.5 turns 56 into 84.

**Recommendation (not approved).** Do not freeze n. Sequence of operations: (1) obtain mask
supervision on permitted development sequences (blocked by B-04); (2) run a bounded pilot, labelled
exploratory, to estimate sd of paired per-sequence ΔAP50 and the comparator's AP50; (3) compute n
under the accepted rule (S-09) and the accepted estimand (S-02), using the maximum over the AP50
endpoint and, if S-07 chooses the bound, the ECE endpoint; (4) record every input in
`14_VALIDATION/g5_power_planning_v1.inputs.json` and the preregistration artifact; (5) freeze before
any holdout access. Until step 5, the gate is not adequately powered and no sample-size claim may be
made.

**Required owner approval.** S-10 (α, power, sd source, exclusion rate, design effect), plus D-09
(approved discipline) and the data authorizations (D-01/D-10/D-11/D-14).

**Independent reference tests.** Present: hand-calculated n = 126 for (Δ = 0.10, sd = 0.40),
margin-based n = 56, monotonicity, MDE round-trip, exclusion inflation, input validation. Still
required: reproduction of the final calculation by an independent implementation before freeze.

---

## 11. S-11 — Frame identity and provenance requirement

**Current implementation behaviour.** `_frame_key` (`detection.py:135-139`) groups by
`(sequence_id, frame_id)` when `frame_id` is present and by `sequence_id` alone when it is `None`.
Missing `frame_id` therefore pools every frame of a sequence into one matching group, allowing a
prediction in one frame to match a ground-truth box in another. `DetectionCandidate.frame_id` and
`GroundTruth.frame_id` are optional (`detection.py:72-85`, `100-111`).

**Current contract wording.** §3.3–§3.4 describe per-frame detection but never require `frame_id`;
the audit (§1.5) flagged the assumption. `g5-eval-v2` §4.1 refers to "a candidate detection on a
held-out frame", implying, but not enforcing, a frame key.

**Available alternatives.**

1. Require a non-null `frame_id` and raise when it is missing (fail closed).
2. Pool by sequence when missing (current). On a single-object sequence this can inflate TP counts,
   because one prediction may match any frame's box, and it corrupts the calibration target.
3. Synthesize a frame index from list position. Rejected: fabricates provenance.

**Measured consequences.** Cross-frame matching is not merely theoretical: in a sequence where the
object stays near the image centre, a single prediction can exceed IoU 0.50 against several frames'
boxes, and every such match is counted as a true positive in both AP and calibration. That would
report per-frame localization the model never performed. The failure is silent, which is the worst
property for a confirmatory gate.

**Recommendation (not approved).** Require a non-null `frame_id` on every candidate and ground
truth and raise a `ValueError` otherwise; record the authoritative `(sequence_id, frame_id)` pair in
the result artifact. This is arguably an implementation-conformance fix rather than a scope change,
but it changes failure behaviour, so it is presented as S-11 for confirmation and is **not**
implemented in this stage.

**Required owner approval.** S-11 (confirmation; no scientific threshold changes).

**Independent reference tests.** Present: matching is per frame when IDs are supplied. Still
required after the change: a test that missing `frame_id` raises, and a regression that legitimate
per-frame matching is unchanged.

---

## 12. Stage 2 exit — owner decision matrix

Recommendations were advisory at drafting. Statuses below now point to
`G5_OWNER_DECISION_RECORD_2026-11-28.md`; the recommendation column is retained unaltered.
"Blocks" names what cannot be finalized until the decision is transcribed.

| ID | Decision | Recommendation | Maps to | Blocks | Status |
|---|---|---|---|---|---|
| S-01 | AP integration convention | All-point (VOC 2010+), applied to both arms | ADR-016 D-2a | `g5-eval-v2` §3.2 normative text; preregistration | **DECIDED 2026-11-28** (`G5_OWNER_DECISION_RECORD_2026-11-28.md`) |
| S-02 | Primary AP estimand and aggregation | Category-balanced macro of per-sequence AP50; per-category and pooled as diagnostics | ADR-016 D-2a | Gate statistic; bootstrap interpretation; power inputs | **DECIDED 2026-11-28** (approved, strict) |
| S-03 | Empty-GT / empty-population semantics | Exclude GT-free sequences, require zero in confirmatory population; empty population is an error | ADR-016 D-2a | Gate statistic; exclusion rule | **DECIDED 2026-11-28** (approved; empty-frame distinction explicit) |
| S-04 | Tie-breaking | Tied-threshold curve + canonical-id matching tie-break | ADR-016 D-2a | Evaluator implementation change | **DECIDED 2026-11-28 — REFINED** (IoU-first sort not approved; confidence-ordered group matching) |
| S-05 | Candidate population | All 64 queries per frame; no threshold/NMS; count verified | ADR-016 D-0a | Calibration population; AP population; preregistration | **DECIDED 2026-11-28** (comparator compatibility a prerequisite) |
| S-06 | Calibration empty-sequence / failure semantics | Failure aborts; no-candidate sequences reported and excluded; require zero | ADR-016 D-0a | Calibration aggregation; exclusion rule | **DECIDED 2026-11-28 — REVISED** (zero candidates is a contract failure; GT-free sequence is an S-03 integrity failure) |
| S-07 | ECE acceptance | Point ≤ 0.05 as gate, upper bound mandatory in report | ADR-016 D-0a | Calibration gate; power plan (if bound chosen) | **DECIDED 2026-11-28** (option 1) |
| S-08 | Brier acceptance and sign | Two-sided 95% interval entirely < 0; `Δ = RHAN − prior` | ADR-016 D-0a | Calibration gate | **DECIDED 2026-11-28** (approved) |
| S-09 | AP50 interpretation | Rule A: `LCB95(Δ) > M` | ADR-016 D-2a | Gate statistic; sample size | **DECIDED 2026-11-28** (Rule A) |
| S-10 | Sample size and power inputs | Do not freeze n; pilot then frozen calculation with sd of paired Δ | ADR-016 D-09/D-2a | Confirmatory power claim | **DECIDED 2026-11-28** (Option A; α = 0.05 one-sided, power 0.80 fixed) |
| S-11 | Frame-key requirement | Require `frame_id`, raise when missing | Implementation conformance | Evaluator implementation change | **DECIDED 2026-11-28** (plus authoritative frame manifest and referential integrity) |

Decisions already approved and **not** reopened here: D-02 (baseline-relative gate, M = +0.10),
D-03…D-09, D-12, D-13, D-15. Pending institutional decisions: D-01, D-10, D-11, D-14 (see
`G5_EXTERNAL_AUTHORIZATION_AUDIT.md`).

### What remains frozen after this stage

- **Nothing new is frozen.** No convention above is normative, no margin is recorded in a
  preregistration artifact, no sample size exists, `g5-eval-v2` remains DRAFT, and ADR-016 remains
  PROPOSED.
- The evaluator's current behaviour is unchanged. S-04 and S-11 would require implementation changes,
  which were deliberately not made without approval.
- The new reference modules (`ap_conventions.py`, `acceptance.py`, `power.py`) are non-normative,
  are not imported by the evaluator, and are not exported from `rhan_atlas.evaluation`.
- G5 remains NOT RUN. No holdout was opened. No data was acquired. No model was trained.
- Synthetic numbers in this document are evaluator-sensitivity illustrations, **never** G5 evidence.

### Exact exit criteria for Stage 2

Stage 2 is complete as a decision package. It closes only when, for each of S-01…S-11, the owner
records one option in ADR-016 (or in a successor decision record) with a date and approver, and the
chosen options are transcribed into the normative `g5-eval-v2` contract and the preregistration
template. Until then, Stage 3's normative transition stays stopped.

---

## Provenance

- Independent audit: `WAVE_03_G5_V2_INDEPENDENT_AUDIT.md` §1.5, §3.1, §3.7, §4.4, §5.
- Draft contract: `WAVE_03_G5_V2_EVALUATION.md` (`g5-eval-v2`), §3, §4.
- ADR: `16_ARCHITECTURE_DECISIONS/ADR_016_G5_SCOPE_RECONCILIATION.md` (PROPOSED).
- Planning discipline: `16_ARCHITECTURE_DECISIONS/ADR_014_EXPERIMENTAL_POWER_PLANNING.md`.
- Non-normative reference code: `rhan_atlas/evaluation/ap_conventions.py`, `acceptance.py`, `power.py`.
- Reference tests: `tests/test_rhan_atlas_g5_v2_semantics_reference.py` (25 passed).
- No commit. No threshold changed. No training. No acquisition. G5 NOT RUN.
