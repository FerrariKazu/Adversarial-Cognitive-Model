# G5-v2 — Owner Decision Record (2026-11-28)

**Status:** OWNER DECISIONS RECORDED (S-01 … S-11; R-01 … R-04 accepted at owner level) ·
**G5 NOT RUN** · **ADR-016 UNCHANGED (PROPOSED)** · **`g5-eval-v2` STILL DRAFT** ·
**G4 FAIL (unchanged)** · **U-01 OPEN** · **Wave 4 BLOCKED** · **No threshold changed** ·
**No data acquired, no model trained, no holdout constructed or opened, no commit**
**Date:** 2026-11-28

> **Addendum 2026-11-29 — OD-D14-1 … OD-D14-6 OWNER-APPROVED.** The six D-14 design decisions
> proposed in §16.1 are now owner-approved, with their exact proposed scope preserved. The R-04
> reclassification (§16.2) and the G4/G5 wording correction (§16.3) are recorded separately as
> approved documentation corrections, not as gate changes. **Nothing else is frozen:** ADR-016,
> `g5-eval-v2`, H-0, H-2a, the evaluator and the final preregistration remain unfrozen. See §17.

**Supersedes as decision record:** the candidate decisions in
`G5_OWNER_DECISION_PACKAGE.md` §1 and `G5_V2_EVALUATION_SEMANTICS_DECISIONS.md` §12.
Both documents are retained unaltered as the proposal history.
**Predecessors:** `G5_OWNER_DECISION_PACKAGE.md`, `G5_CRITICAL_PATH_RECONCILIATION.md`,
`G5_V2_EVALUATION_SEMANTICS_DECISIONS.md`, `G5_AGGREGATION_ESTIMAND_RECONCILIATION.md`,
`G5_DATA_USE_CONFLICT_ADJUDICATION.md`, `G5_D14_SOURCE_INDEPENDENCE_ASSESSMENT.md`,
`G5_QUARANTINE_CONTAMINATION_REPORT.md`

This record writes down the owner's decisions. It does not execute them: no acquisition, training,
holdout work or evaluation follows from it, and no gate status, acceptance threshold, ADR-016 text or
`g5-eval-v2` contract text is changed by it. Decisions become normative for a G5 run only when they
are transcribed into `g5-eval-v2` and a frozen preregistration artifact. Until then they are the
recorded owner intent that those artifacts must implement.

---

## 0. Decision identifier mapping

The owner's decision memo numbered the matching-rule item "S-03" and omitted an explicit S-04. The
package and Stage 2 record number empty-ground-truth semantics S-03 and tie-breaking S-04. This
record uses the package numbering; the mapping is stated so nothing is ambiguous.

| Package ID | Subject | Owner memo label | Disposition |
|---|---|---|---|
| S-01 | AP integration convention | S-01 | **APPROVED** — VOC 2010+ all-point |
| S-02 | Primary AP estimand / aggregation | S-02 | **APPROVED** — category-balanced sequence AP, strict form |
| S-03 | Empty ground truth, empty sequences, empty populations | inside S-02 memo text | **APPROVED** — and the empty-frame vs GT-free-sequence distinction is now explicit |
| S-04 | Deterministic tie-breaking / matching | memo's "S-03" | **PRINCIPLE APPROVED, REFINED** — exact IoU-first sort **NOT** approved |
| S-05 | Candidate population | S-05 | **APPROVED**, comparator compatibility an explicit prerequisite |
| S-06 | Calibration empty-sequence / failure semantics | S-06 | **APPROVED AS REVISED** — fail-closed; package wording withdrawn |
| S-07 | ECE acceptance | S-07 | **APPROVED** — option 1 (point gate + mandatory bound) |
| S-08 | Brier acceptance | S-08 | **APPROVED** as proposed |
| S-09 | AP50 statistical interpretation | S-09 | **APPROVED** — Rule A |
| S-10 | Sample size and power | S-10 | **APPROVED** — Option A + fixed planning inputs + safeguards |
| S-11 | Frame identity and provenance | S-11 | **APPROVED WITH ADDITIONS** — frame manifest + referential integrity |

R-01, R-02, R-03 and R-04 are **accepted at owner level** (§7). Their operational transcription into
the authorization registry is an administrative step, not a new decision.

---

## 1. S-01 — AP integration convention

**Decision:** Adopt **VOC 2010+ all-point interpolated AP** as the single AP integration convention,
applied identically to the candidate and the comparator, named in `g5-eval-v2` §3.2 and ADR-016 D-2a
when those texts are next revised, with the implementation code hash recorded in the preregistration.
Eleven-point and 101-point values are diagnostics only and never the gate value.

**Normative wording:**

> AP50 is computed with all-point interpolation: precision is made monotonically non-increasing from
> the right, and area is integrated over the full recall range as Σ (Δrecall × interpolated
> precision). The same implementation and convention apply to every arm. Eleven-point and 101-point
> values may be reported as labelled diagnostics and do not enter any acceptance decision.

**Consequence accepted:** the convention changes absolute AP by roughly 1.1 pp on the illustrative
fixture (all-point 0.4633 vs eleven-point 0.4740). It is fixed before any run, so it cannot be chosen
after seeing results.

**Implementation status:** implemented and verified (2026-11-28). `ap50` integrates all-point area
over the recall range with a right-to-left precision envelope; the S-04 matching change does not
alter the integration convention. Tests: `tests/test_rhan_atlas_g5_v2_semantics_reference.py`.
`g5-eval-v2` transcription is still required.

---

## 2. S-02 — Primary estimand and aggregation (strict)

**Decision:** The primary gate statistic is the **category-balanced macro of per-sequence AP50**:
compute one AP50 per sequence, average within category, then average the category means with equal
weight. Every evaluated category carries equal weight regardless of its number of sequences; every
evaluated sequence carries equal weight within its category. Pooled, frame-macro and plain
sequence-mean values are **diagnostics only** and are never substituted for the gate statistic.

**Estimand:**

> Expected AP50 for a category drawn uniformly from the evaluated category set and a sequence drawn
> uniformly from that category's evaluated sequences in the confirmatory population.

**Strict-form consequences accepted:**

- A category with few sequences is not down-weighted; the category-balanced estimand is not the
  sequence-population average.
- Unequal sequence counts per category are handled by the two-stage mean, not by pooling frames.
- Unequal sequence lengths are handled by computing AP50 per sequence first; frames are never pooled
  across sequences before the estimate.
- A category with no evaluable sequence is excluded from the macro and reported by name; it is not
  silently averaged in as zero, and it is not replaced by another category.
- The category set and per-category sequence counts are fixed in the preregistration. Changing them
  after seeing AP50 is a recorded protocol deviation, not an analysis choice.

**Empty-frame vs entirely GT-free sequence (now explicit in the specification):**

> **Empty frame.** A frame that contains no valid ground-truth box for the evaluated category but
> belongs to a sequence that contains at least one frame with valid ground truth for that category.
> An empty frame is an ordinary evaluation frame. Its predictions are false positives, and the frame
> is retained in both the AP and calibration populations.
>
> **Entirely GT-free sequence.** A sequence in which no frame contains a valid ground-truth box for
> the evaluated category. An entirely GT-free sequence is **excluded from the AP estimand** and
> reported with its identifier and count. The confirmatory population is required to contain **zero**
> entirely GT-free sequences; any occurrence is a data-integrity failure, not a score.
>
> The two cases are not interchangeable. Only the second is excluded, and only the second is a
> confirmatory integrity failure. An empty frame inside a valid sequence is never excluded.
>
> A category with no valid ground truth anywhere in the evaluated population is excluded from the
> macro and reported. An entirely empty evaluated population is an evaluation error, never AP = 0 and
> never a pass.

**Consequence accepted:** on the illustrative fixture the pooled category-macro (0.4633) and sequence
mean (0.6612) differ by 0.1979, about twice the margin; the pooled-vs-category-balanced difference is
0.0770. The aggregation choice is fixed before any run.

**Implementation status:** implemented and verified (2026-11-28).
`rhan_atlas/evaluation/aggregation.py::category_balanced_sequence_ap50_report` fixes the category set
and sequence population from the supplied manifest assignment, computes one AP50 per sequence, averages
within category, then averages categories unweighted. `evaluate_confirmatory_ap50` records
`estimand = "category_balanced_sequence_ap50"` and `ap_integration = "all_point"`. Tests:
`tests/test_rhan_atlas_g5_approved_contract.py`.

**Paired uncertainty (F-01 resolution, 2026-11-28):** `bootstrap.py::category_balanced_paired_bootstrap`
resamples sequences independently within each category with the observed per-category count, applies
the same resampled indices to both arms, and recomputes the two-stage category-balanced paired
difference in every replicate. `aggregation.py::category_balanced_sequence_ap50_paired_report`
computes both arms on one ground-truth population and the authoritative category assignment, and
refuses a pairing whose scored-sequence, category or exclusion sets differ. The previous
`paired_sequence_bootstrap` remains for the S-08 Brier criterion and diagnostics only; it estimates
the sequence-population mean difference and is not the S-02 gate statistic. Tests:
`tests/test_rhan_atlas_g5_category_balanced_bootstrap.py` (23 tests; independent two-stage reference,
from-scratch reference bootstrap, exhaustive small-case replicate enumeration, variance
decomposition, category composition, pairing, missing categories, GT-free exclusion, reproducibility
and the 10-vs-1 discrimination case).

---

## 3. S-03 — Empty ground truth, empty sequences, empty populations

**Decision:** Approve the strict policy as written in §2:

1. GT-free sequences are excluded from AP, reported with identifiers and counts; zero are permitted
   in the confirmatory population, and any occurrence there is a data-integrity failure.
2. Categories with no GT are excluded from the macro and reported.
3. An entirely empty population is an evaluation error, not AP = 0 and not a pass.
4. A vacuous AP = 1.0 for "no object, no prediction" is withdrawn as a scored convention.

**Interaction with S-06:** the calibration-side treatment of a GT-free sequence is governed by S-06 as
revised in §7 below. In the confirmatory population, a GT-free sequence is an integrity failure and
does not become an ordinary calibration observation. Empty frames inside a valid sequence remain
ordinary false-positive frames in both evaluations.

**Implementation status:** implemented and verified (2026-11-28). `ap50` raises on a GT-free
population; `sequence_ap50` returns only sequences with ground truth;
`category_balanced_sequence_ap50_report` excludes and reports GT-free sequences, raises for zero in a
confirmatory run, reports categories with no GT, and raises on an empty population. Tests:
`tests/test_rhan_atlas_g5_approved_contract.py`, `tests/test_rhan_atlas_g5_v2_semantics_reference.py`.

---

## 4. S-04 — Deterministic matching: principle approved, sort refined

**The exact package proposal — matching pairs ordered by `(IoU descending, score descending,
canonical candidate_id ascending)` — is NOT approved.** It can give a ground-truth object to a
lower-confidence detection before a higher-confidence detection is considered, which interferes with
the quantity AP is meant to measure: the quality of the confidence ranking.

**Approved principle:** separate confidence ranking from matching ambiguity. Predictions are ranked
by confidence; equal-confidence predictions are matched as a group; within a group, matching is a
deterministic one-to-one assignment.

**Normative algorithm:**

1. Group all predictions by exact confidence score. Sort the score groups in descending score order.
   Distinct scores are never reordered relative to one another.
2. Treat each equal-score group as one threshold group. The whole group enters the
   precision–recall curve at the same threshold, together; the curve never splits a tied group.
3. Within a group, match one-to-one against ground-truth objects not already consumed by a
   higher-confidence group, using only pairs with IoU at or above the AP IoU threshold.
4. The assignment must **maximise the number of valid matches** (maximum-cardinality bipartite
   matching). Among maximum-cardinality assignments, choose the one with the greatest total IoU.
   Remaining exact ties are resolved deterministically by canonical `candidate_id` ascending, then
   canonical ground-truth identifier ascending. Positional index and input order are never used.
5. A group's matches and unmatched predictions are then added to the PR curve at that group's
   threshold. Cumulative TP/FP counts update once per group.
6. Predictions below the IoU threshold against every available ground truth are false positives; they
   are not discarded.

**Required invariance and audit tests before freeze:**

- candidate-order invariance: permuting candidate input order cannot change AP;
- ground-truth-order invariance: permuting GT input order cannot change AP;
- duplicate detections: identical boxes/scores are each retained and matched at most one-to-one;
- heavily quantised confidence scores: large equal-score groups remain one threshold group and do not
  change AP under permutation;
- a full re-run of the independent evaluator audit suite;
- a property test over random permutations of a multi-group fixture.

**Consequence accepted:** the current index-ordered matching can swing AP by 0.25 on a two-GT case
purely from input order. The refined rule removes that dependence without fabricating a ranking.

**Implementation status:** implemented and verified (2026-11-28). `match_detections` processes
sorted frame populations in descending exact-score groups; each group is solved as a maximum-cardinality
bipartite matching with a lexicographic min-cost flow (cardinality first, total IoU second, canonical
tie mask last), and `ap50` adds the whole group at one threshold. The legacy global IoU-descending
sort is no longer used by the evaluator. Tests: `tests/test_rhan_atlas_g5_tied_matching_oracle.py`
(independent brute-force oracle over 40 random populations, plus targeted cardinality, IoU,
canonical-ID, duplicate, quantised-score and permutation tests) and
`tests/test_rhan_atlas_g5_v2_independent_audit.py`.

---

## 5. S-05 — Candidate population and the output contract

**Decision:** All **64 genuine emitted queries per frame** are evaluated. No confidence threshold and
no NMS may be applied before primary AP or primary calibration. Per-frame candidate count is verified
against the contract (exactly 64) for every frame. The candidate and the comparator are evaluated on
the same population under the same output contract. A high-confidence slice may be reported as a
labelled diagnostic only and never as the gate.

**Comparator compatibility is an explicit prerequisite:** the comparator must produce the same
per-frame candidate population contract (64 candidates per frame, same fields, same frame identity)
or the comparison is not run. If the comparator cannot meet the contract, that is a design blocker to
be resolved before training, not a reason to filter the candidate's output.

**Normative wording:**

> For every valid frame, exactly 64 candidate detections are emitted and evaluated. Scores are used
> for ranking only; they do not remove candidates. No NMS and no confidence floor are applied before
> AP or calibration. The per-frame emitted count is recorded and checked. Any frame whose count
> differs from 64 is an output-contract failure.

**Consequence accepted:** filtering removes the low-confidence region where miscalibration is
measured (constructed case: ECE ≈ 0.29 over all candidates vs 0.05 after a 0.5 filter). The gate then
tests the filter, not the model.

**Implementation status:** implemented and verified (2026-11-28). `check_evaluation_contract`
rejects any frame whose emitted count differs from 64 and reports the count per frame; the evaluator
applies no confidence floor or NMS. One limitation is recorded explicitly: the evaluator can verify
the count and the frame population, but it cannot prove that the 64 rows were produced by the head
rather than padded upstream. That is an inference-pipeline conformance obligation, not something a
metric test can establish. Tests: `tests/test_rhan_atlas_g5_approved_contract.py`.

---

## 6. S-06 — Calibration semantics, revised to agree with S-03 and S-05

The package's S-06 text is **withdrawn** where it treated a zero-candidate sequence as merely
"calibration undefined" and a GT-free sequence that emits predictions as an ordinary calibration
observation. Under S-05 a valid frame must emit exactly 64 candidates, so zero candidates is a
contract failure, not a legitimate undefined case. Under S-03 the confirmatory population must
contain zero entirely GT-free sequences, so a GT-free sequence is an integrity failure, not an
ordinary row.

**Decision — the following rules replace the package S-06 text:**

1. **Missing sequence record or inference failure** → immediate evaluation failure. The run aborts,
   the failure is recorded with the sequence identifier, no metric is reported for that run, and no
   imputation or silent omission occurs.
2. **Every valid frame must have exactly 64 candidates** under S-05. A frame with zero candidates, or
   any count other than 64, is an **output-contract failure**, not "undefined" and not an excluded
   observation.
3. **A sequence with zero emitted candidates** likewise violates the output contract and fails the
   run. A model may emit 64 extremely low-confidence candidates; that is valid and is evaluated. It
   may not omit predictions.
4. **An entirely GT-free sequence** triggers the S-03 integrity policy. In a confirmatory run it is a
   data-integrity failure and aborts evaluation. In a development/exploratory run it is reported,
   excluded from AP, and never presented as a calibration gate observation.
5. **An empty frame inside an otherwise valid sequence** is retained in both the AP and calibration
   populations; unmatched predictions on it are false positives. It is not excluded and does not
   trigger the GT-free sequence rule.
6. **An empty population** produces an error/undefined result and never a pass.

**Consequence accepted:** silent skipping hides that the model emitted nothing and shrinks the
bootstrap denominator; "contribute 0" turns a missing detection into a perfect calibration claim.
Both are replaced by explicit failure.

**Implementation status:** implemented and verified (2026-11-28).
`evaluate_detection_calibration` raises when a sequence with ground truth emits no candidates and
raises on an empty population; `check_evaluation_contract` aborts on recorded inference failures,
missing or unknown frame records, non-64 candidate counts and GT-free sequences;
`evaluate_confirmatory_calibration` checks full sequence coverage. No path skips silently. Tests:
`tests/test_rhan_atlas_g5_approved_contract.py`, `tests/test_rhan_atlas_g5_v2_independent_audit.py`.

---

## 7. S-07 — ECE acceptance (option 1)

**Decision:** The formal ECE gate is the **point estimate ≤ 0.05**. A **one-sided 95% upper confidence
bound is mandatory** and must be reported alongside the point estimate, together with a statement of
whether the bound is also ≤ 0.05. A point-estimate pass whose upper bound exceeds 0.05 must carry an
explicit uncertainty qualification: it may not be described as demonstrated calibration at 95%
confidence. The binning, aggregation and bound methodology are frozen as part of the decision.

**Frozen methodology:**

- 15 equal-width probability bins over [0, 1], last bin inclusive;
- count-weighted absolute accuracy–confidence gap within each bin, summed to per-sequence ECE;
- unweighted mean of per-sequence ECE over eligible sequences as the point estimate;
- one-sided 95% upper bound by sequence-level bootstrap (percentile method, 1,000 resamples, fixed
  recorded seed) over the same estimand;
- the eligible population is fixed by S-05/S-06 and may not be redefined when constructing the bound.

**Consequence accepted:** on the illustrative fixture the point ECE is 0.3629 and the upper bound
0.4232. A near-threshold case can pass on the point (0.044) while failing on the bound; the
qualification makes that visible without silently tightening the gate. Choosing the point as the gate
means the ECE endpoint is not added to the sample-size calculation.

---

## 8. S-08 — Brier acceptance and ΔBrier direction

**Decision:** Retain the **two-sided 95% interval requirement**. Define
`ΔBrier = Brier_RHAN − Brier_prior`, so negative is better. The gate requires the interval's **upper
endpoint to be strictly below zero** (equivalently, the whole two-sided 95% interval below zero). Both
arms must use identical per-sequence populations and identical per-sequence pairing. The
prior-estimation population hash is recorded in the preregistration. The point estimate and the
one-sided bound are reported as supplementary information, not as the gate.

**Normative wording:**

> ΔBrier = Brier_RHAN − Brier_prior, computed on identical per-sequence populations with paired
> sequence-level resampling. The Brier criterion passes only if the upper endpoint of the two-sided
> 95% confidence interval is strictly below zero. The prior used to form Brier_prior is estimated
> without confirmatory-holdout data; the population hash is recorded.

**Consequence accepted:** on the illustrative fixture ΔBrier = −0.0063 with two-sided interval
[−0.0917, +0.0870]; the point is better but the interval is not, so the gate fails. This is the
intended strictness for a probabilistic-improvement claim.

---

## 9. S-09 — AP50 acceptance rule (Rule A)

**Decision:** Adopt **Rule A**: the gate passes only if the **one-sided 95% lower confidence bound of
the paired ΔAP50 exceeds +0.10** (the approved margin M, unchanged). The rule is applied to the S-02
category-balanced sequence-level estimand. The acceptance rule name is serialized in the result as
`ap50_acceptance_rule = "rule_a_lcb_gt_margin"`; an unknown or missing rule value is rejected.

**Frozen interval convention:**

- paired sequence-level bootstrap over the S-02 estimand;
- 1,000 resamples, percentile method, fixed recorded seed;
- confidence level 0.95, one-sided; the lower bound is the 5th percentile of the bootstrap Δ
  distribution;
- the same sequences and the same pairing are used for both arms;
- the serialized result records the rule name, confidence level, resample count, seed, estimand name
  and bound value.

**Consequence accepted:** Rule A is stricter than a point-plus-positive-bound rule. For Δ_true = 0.20,
M = 0.10, sd = 0.30 it needs 56 paired sequences where a margin-free design needs 14 (one-sided). The
margin is not reduced to fit available data.

**Implementation status (F-01 resolution, 2026-11-28):** implemented and verified.
`acceptance.py::ap50_rule_a_decision` applies `LCB95(ΔAP50) > M` to the category-balanced paired
bootstrap and returns the full S-09 record (rule name, estimand, confidence level, alpha, resample
count, seed, bound quantile, bound value, sidedness, interval method).
`G5EvaluationResult.from_category_balanced_paired_report` computes the bootstrap and the decision in
one path and serializes that record under `ap50_bootstrap`. Tests:
`tests/test_rhan_atlas_g5_category_balanced_bootstrap.py`. `g5-eval-v2` transcription is still
required.

**Unresolved numerical conventions (must be recorded before freeze, not silently inferred):** S-09
fixes 1,000 resamples, the percentile method, a fixed recorded seed, confidence 0.95 one-sided, and the
5th percentile as the lower bound. It does **not** name (1) the PRNG algorithm and draw order or (2)
the quantile interpolation rule. The implementation uses `numpy.random.default_rng(seed)` (PCG64), one
`integers(0, n_c, size=n_c)` draw per category per replicate with categories in sorted order, and
`numpy.percentile` default linear interpolation. These strings are recorded in every result
(`PRNG_CONVENTION`, `QUANTILE_CONVENTION`) and either must be transcribed into `g5-eval-v2` and the
frozen preregistration or replaced by an owner-recorded choice before the evaluator hash is frozen;
changing them after freeze would be a protocol deviation.

---

## 10. S-10 — Sample size, power and planning inputs (Option A)

**Decision:** **Do not freeze n now.** Use an authorized development-only pilot, then a frozen
calculation. Freeze the candidate and comparator before the pilot. Estimate the paired sequence-level
AP50 variance. Use the approved S-02 estimand and S-09 Rule A. Record all planning inputs and the
resulting calculation. Never use holdout results for sample-size planning. If the available sealed
pool cannot support the calculated n, report the achievable MDE or obtain a separately authorized
source — do not reduce the margin, change the rule, or recycle holdout data.

**Planning inputs settled by this decision:**

| Input | Recorded value | Status |
|---|---|---|
| Significance level α | 0.05, one-sided (Rule A) | **owner-fixed now** |
| Target power | 0.80 | **owner-fixed now** |
| Margin M | +0.10 (D-02, unchanged) | approved, frozen only in preregistration |
| Endpoint | S-02 category-balanced per-sequence AP50, paired Δ | fixed |
| Variance input | sd of paired per-sequence ΔAP50 from the development pilot | estimated at pilot |
| Expected effect | ΔAP50 from the development pilot | estimated at pilot |
| Exclusion / missing-data rate | observed in the pilot and recorded | estimated at pilot |
| Design effect | recorded from the category-stratified analysis; if not estimable, a conservative value is fixed **before** the calculation | recorded before calculation |
| Test procedure | paired sequence bootstrap, 1,000 resamples, percentile | fixed |
| Equation version | `g5-paired-normal-approx-v1` (or a successor recorded before use) | fixed |

α and power are planning inputs, not acceptance thresholds; they may be changed only by a recorded
amendment made **before** the calculation, never after seeing n or pilot results.

**Model-freeze and no-selection safeguards:**

1. Candidate weights, calibration mapping, inference code and configuration are frozen with hashes
   before the pilot.
2. The comparator is trained and frozen under the same protocol before the pilot.
3. The pilot is labelled exploratory and uses permitted development sequences only; it never touches
   the sealed holdout.
4. The pilot may estimate variance and effect size. It may **not** be used to choose among model
   variants, tune thresholds, select the estimand, or revise the acceptance rule.
5. If the model changes after the pilot, the pilot is invalid for planning: a new pilot and a new
   freeze are required, both recorded.
6. Pilot sequences are never reused as confirmatory sequences.
7. No sample-size claim exists until the calculation is recorded and the preregistration is frozen.

**Consequence accepted:** the ADR-014 "discordance" input is a paired-binary McNemar quantity and is
not valid for a continuous AP50 endpoint; the Stage 1D McNemar table must not be reused. The Forge
≈1,300 estimate remains REPORTED/UNVERIFIED and is not adopted.

---

## 11. S-11 — Frame identity, frame manifest and referential integrity

**Decision:** Frame identity is **mandatory**, and it is backed by an authoritative manifest:

1. Every candidate and every ground-truth box must carry a non-null `(sequence_id, frame_id)` pair;
   a missing `frame_id` raises `ValueError`. The sequence-only pooling fallback is withdrawn.
2. The evaluated frame population is defined by an **authoritative frame manifest** whose content hash
   is recorded in the preregistration and in the result artifact.
3. **Referential-integrity checks** run before evaluation: every candidate frame and every GT frame
   must resolve to exactly one manifest entry; duplicate manifest entries are rejected; a manifest
   frame with no evaluated record, or an evaluated record with no manifest frame, is an error, not a
   silent omission; sequence and frame identifiers must agree with the manifest pairing.
4. Per-frame candidate counts (S-05) and per-sequence frame counts are checked against the manifest.
5. The result artifact records the manifest hash and the per-frame `(sequence_id, frame_id)` keys.

**Consequence accepted:** cross-frame matching silently inflates true positives and corrupts the
calibration target; it is the worst failure mode for a confirmatory gate because it is silent.
Referential integrity converts it into a detectable error.

**Implementation status:** implemented and verified (2026-11-28). `_frame_key` raises on a missing
`frame_id`; `FrameManifest` records `(sequence_id, frame_id, has_ground_truth)` including explicit
empty frames, uses the project canonical JSON/SHA-256 convention, and `check_evaluation_contract`
enforces bidirectional coverage, uniqueness, category agreement and optional hash verification.
Tests: `tests/test_rhan_atlas_g5_approved_contract.py`.

---

## 12. Authorization requests R-01 … R-04

The owner **accepts R-01, R-02, R-03 and R-04** at owner level, effective 2026-11-28, with the scopes
and conditions written in `G5_OWNER_DECISION_PACKAGE.md` §2.3–§2.6. They are no longer open owner
decisions.

| Request | Decision | Owner-level effect |
|---|---|---|
| R-01 / D-01 | **ACCEPTED** | CO3D v2 development data use and storage for G5-v2 under the stated non-commercial research purpose; D-01 satisfied at owner level |
| R-02 | **ACCEPTED** | Annotation/mask acquisition and local storage for a frozen development subset, mask→box derivation recorded as derived |
| R-03 / D-10 | **ACCEPTED** | Detection-head training and calibration fitting on validation sequences only; frozen Stage 1C checkpoints untouched |
| R-04 / D-14 | **ACCEPTED** | Construction, sealing and one-time opening of a sequence-disjoint confirmatory holdout from the authorized source |

**Recording boundary (administrative, not a new decision):** this acceptance is recorded here with the
date. The operational authorization registry is not hand-edited: it reports categories as granted only
when the accepted scope is transcribed with approver identity, role, date and instrument, as its
fail-closed design requires. That transcription is an administrative task before acquisition, not a
reopening of R-01…R-04. No acquisition, download, training, holdout reservation, sealing or opening is
performed by this record, and publication/redistribution rights are not implied beyond the accepted
scope.

D-11 (uCO3D) is **not** accepted by this record. uCO3D remains a fallback only, requiring its own ADR,
licence record, ontology mapping and near-duplicate audit.

---

## 13. What is now decided, and what it does not change

**Decided:** S-01 … S-11 as above; R-01 … R-04 accepted at owner level.

**Unchanged:** G5 remains NOT RUN; G4 remains FAIL; U-01 remains OPEN; Wave 4 remains BLOCKED; ADR-016
remains PROPOSED and is not edited; `g5-eval-v2` remains DRAFT; the acceptance margin (M = +0.10) and
all other thresholds are unchanged; the 1,019-sequence exposure classification and quarantine
registry are unchanged; all historical findings are preserved; no data was acquired, no model trained,
no holdout constructed or opened, no commit made; all 16 ambitions remain committed.

**Still required before a G5 run:**

1. Transcribe S-01 … S-11 into `g5-eval-v2` and the preregistration template (successor record to
   ADR-016; ADR-016 itself is not edited here).
2. Transcribe the implemented evaluator semantics into `g5-eval-v2` and the preregistration template.
   The implementation itself is complete and verified: refined tie-group matching (S-04), the
   fail-closed output contract (S-05/S-06), the frame manifest / referential integrity (S-11),
   category-balanced aggregation (S-02/S-03) and the serialized rule name (S-09).
3. Transcribe R-01 … R-04 into the authorization registry with approver identity and date.
4. Amend D-14 wording; freeze the reservation rule (H-0); reserve, audit and seal (H-1…H-4).
5. Train candidate and comparator and freeze them (H-5).
6. Run the development-only pilot and compute n (H-6), then freeze the preregistration (H-7).
7. Execute G5 once (H-8, H-9).

The order remains: decisions → transcription → D-14 amendment → reserve/audit/seal → training →
pilot → n → freeze → Stage 9. The holdout is reserved and sealed before development outcomes can
influence its selection; the pilot cannot precede trained heads.

---

## 14. Reversibility

Every decision in this record is reversible until the preregistration is frozen. After freeze, a
change is permitted only as a recorded protocol deviation with a new preregistration, and the holdout
may not be reopened to accommodate it. The refinements in S-04 and S-06 are stricter than the package
proposals; reverting them later would be a relaxation and would require an explicit owner decision.

---

## 15. Implementation record (2026-11-28)

| Decision | Implementation | Verification |
|---|---|---|
| S-01 | `detection.ap50` all-point envelope integration, unchanged convention | `test_rhan_atlas_g5_v2_semantics_reference.py` |
| S-02 / S-03 | `aggregation.category_balanced_sequence_ap50_report`; `sequence_ap50` excludes GT-free sequences; `ap50` raises on GT-free populations | `test_rhan_atlas_g5_approved_contract.py`, `test_rhan_atlas_g5_aggregation_reconciliation.py` |
| S-02 / S-09 uncertainty | `bootstrap.category_balanced_paired_bootstrap` (within-category paired resampling, one-sided 5th-percentile LCB); `aggregation.category_balanced_sequence_ap50_paired_report`; `acceptance.ap50_rule_a_decision`; `G5EvaluationResult.from_category_balanced_paired_report` | `test_rhan_atlas_g5_category_balanced_bootstrap.py` (23 tests; independent reference, exhaustive enumeration) |
| S-04 | `detection.match_detections` confidence-group maximum-cardinality / total-IoU / canonical-ID matching; `detection.ap50` group thresholds | `test_rhan_atlas_g5_tied_matching_oracle.py` (independent oracle + permutations), `test_rhan_atlas_g5_v2_independent_audit.py` |
| S-05 / S-06 | `g5_contract.check_evaluation_contract` (64 candidates/frame, failure aborts, GT-free integrity); `detection_calibration` raises instead of skipping | `test_rhan_atlas_g5_approved_contract.py` |
| S-07 / S-08 | Existing point-ECE / two-sided-Brier helpers unchanged and compatible; no default changed | `test_rhan_atlas_g5_v2_semantics_reference.py` |
| S-09 | `G5EvaluationResult.ap50_acceptance_rule` serialized and validated | `test_rhan_atlas_g5_approved_contract.py` |
| S-10 | Power arithmetic unchanged; α = 0.05 one-sided and power = 0.80 remain planning inputs | `test_rhan_atlas_g5_v2_semantics_reference.py` |
| S-11 | `g5_contract.FrameManifest` / `FrameRecord` / `check_evaluation_contract`; mandatory frame identity | `test_rhan_atlas_g5_approved_contract.py` |

**Verification totals:** 218 focused G5 tests and 418 `test_rhan_atlas_*` tests pass. The S-04
independent oracle enumerates all partial matchings for 40 random small populations; it does not call
the production matcher. Manifest `sha256sum -c` is recorded in `VERIFICATION_LOG.md`.

**Limitations stated, not hidden:** (1) the 64-candidate count is enforceable, but the evaluator
cannot prove the rows came from the head rather than being padded upstream; that remains an
inference-pipeline conformance obligation. (2) The matching oracle is exhaustive only for small
populations; larger confirmatory populations rely on the algorithm plus targeted invariants. (3) No
G5 metric, holdout access, acquisition or training occurred; these tests establish evaluator
conformance, not scientific evidence. (4) `g5-eval-v2` and the preregistration template still need the
recorded decisions transcribed, and no preregistration may be frozen before that.

**Implementation record addendum (2026-11-28, F-02..F-09 and F-14):** `G5EvaluationResult` now
rejects an inconsistent `passed` flag (F-02); confirmatory entry points require the candidate count,
manifest hash, and authoritative category assignment and cannot disable them (F-03/F-04); a paired
confirmatory entry point enforces identical populations and exclusions (F-05); residual tied matching
uses a superincreasing canonical tie weight (F-06); multi-frame and exact-tie coverage was added
(F-07); `ap50`/`sequence_ap50` gained a strict mode that raises on GT-free sequences (F-08);
non-string identifiers are rejected rather than coerced (F-09); and every AP50 acceptance path
serializes `rule_a_lcb_gt_margin` (F-14). The F-01 bootstrap now raises on a missing preregistered
category in a confirmatory population. Tests: `tests/test_rhan_atlas_g5_contract_remediation.py`
(19 tests) plus the existing F-01 suite. F-10..F-13 remain open.

**Implementation record addendum (2026-11-28, F-10 status A and F-11):**
`rhan_atlas/inference/provenance.py` adds a fail-closed, content-addressed 64-query provenance
contract. Raw head output is a deterministic NPZ with exactly four little-endian arrays:
`objectness_logits` `<f4` (64,), `boxes` `<f4` (64,4), `category_logits` `<f4` (64,C) and
`query_slots` `<i2` (64,) literal 0..63; the artifact SHA-256 is the SHA-256 of those exact bytes.
`InferenceSpec` binds the implementation id/hash, frozen checkpoint hash, canonical config hash,
ordered category names and decoder `rhan-query-decoder/v1`
(`score=sigmoid(objectness)`, raw box, `argmax(category_logits)`). `QueryProvenanceManifest` binds the
authoritative `FrameManifest` hash and one record per `(sequence_id, frame_id)`. `DetectionCandidate`
now carries optional `query_slot`, `raw_output_sha256`, `inference_sha256`, `checkpoint_sha256`,
`config_sha256` and `decoder_version`; `candidates_from_raw` derives exactly 64 candidates with those
fields. `evaluate_confirmatory_ap50_provenanced` verifies the entire contract, including mandatory non-null
preregistered frame-manifest and provenance-manifest hashes, before delegating to the existing
confirmatory AP50 path.

Verification: `tests/test_rhan_atlas_g5_query_provenance.py` (22 tests) uses synthetic raw fixtures
and an independent reference decoder to reproduce all 64 candidates from the content-addressed
artifact. Negative tests cover missing/duplicate/padded slots, cross-frame reassignment, wrong
checkpoint/inference/config hashes, modified raw bytes, candidate/raw box or score mismatch, decoder
frame-manifest or provenance-manifest mismatch, missing frame records/artifacts, extra or missing raw
frames, and non-canonical raw dtype/shape. All 22 pass. **F-10 is status A (contract implemented and synthetically
verified). Status B is not claimed:** no frozen trained head was executed and no genuine model
emission was observed. Content addressing and reproducible derivation are not cryptographic execution
attestation; proving that the arrays came from running the declared checkpoint on the source frame is
a remaining real-model obligation.

**F-11:** the declared environment is Python 3.10.12 with `jsonschema==4.23.0`, `referencing==0.37.0`,
`jsonschema-specifications==2025.9.1`, `attrs==26.1.0`, `rpds-py==0.30.0`, `pytest==9.0.2`, plus the
existing scientific stack (`numpy==2.2.6`, `torch==2.9.1`, `scipy==1.15.3`, `pandas==2.3.3`,
`Pillow==12.2.0`). No schema validation or test assertion was weakened. In an isolated working copy
with `.git` restored, the chunked full suite produced **1,181 passed, 1 failed, 13 skipped** (1,195
collected). The sole failure is the pre-existing absence of
`checkpoints/rhan_next_ais_hpc_best.pth`, which makes `test_ablation_matrix.py::
test_train_command_d_correct_flags` expect a `--target-ckpt` flag the runner only emits when the base
checkpoint exists; it is a data condition, not an F-10/F-11 regression. The focused
`test_rhan_atlas_*` run is 482 passed. No G5 execution, holdout access, training, calibration fitting,
threshold change or commit occurred; G4 remains FAIL, G5 remains NOT RUN, and Wave 4 remains BLOCKED.

---

## 16. Addendum — D-14 design amendment and R-04 reclassification (PROPOSED, not decided)

> **Superseded in status by §17 (2026-11-29), text preserved as proposal history.** The six
> decisions below are now owner-approved; the wording in this section records what was proposed.

This section does **not** record a decision. It records that six owner decisions are now
proposed and await signature, and that one earlier item (R-04) is reclassified. The proposal text
is `G5_D14_DESIGN_AMENDMENT.md`; nothing in it is approved by this addendum.

### 16.1 Proposed D-14 decisions (NOT APPROVED)

| ID | Proposed decision | Depends on |
|---|---|---|
| OD-D14-1 | Primary eligibility floor: ≥ 3 protocol-listed frames per sequence | — |
| OD-D14-2 | Pre-declared sensitivity population: ≥ 6 protocol-listed frames | OD-D14-1 |
| OD-D14-3 | Exclude the ten `set_lists_manyview_test_0` sequences; preserve them as a documented protocol reserve | — |
| OD-D14-4 | Retain all ten original categories; no category removed for feasibility | — |
| OD-D14-5 | Reopen D-14's n = 100–200 / 10–20-per-category requirement; permit unequal per-category counts constrained by post-audit clean capacity, all-ten representation, development-only paired per-sequence AP50 variability, and a prospective power calculation under S-02 / S-09 Rule A | OD-D14-1, OD-D14-4 |
| OD-D14-6 | Explicit stop condition: if capacity cannot achieve the preregistered power, report the achievable MDE or obtain a separately authorised source — no margin reduction, no α change, no category drop, no many-view admission | OD-D14-5 |

**What this addendum does not do:** it does not approve any of the six; it does not freeze H-0;
it does not change S-02, S-03, S-09, the +0.10 margin (D-02), the near-duplicate thresholds, or
the category set; it does not permit reservation, sealing or acquisition; it does not touch
ADR-016 or `g5-eval-v2`.

### 16.2 R-04 — reclassified from authorization blocker to custody controls

R-04's request text bundled an **institutional authorization** (permission to use CO3D v2 data
for a confirmatory evaluation) with **substantive custody and integrity controls** (custodian,
access procedure, one-shot rule, deviation policy, sealing, ledger). Only the first is paperwork,
and it is already covered by the previously established professor permission for non-commercial
academic research on CO3D v2.

| Component | Disposition |
|---|---|
| Institutional authorization to construct and evaluate a confirmatory holdout | **not a blocker** — covered by the professor permission; the §12 owner acceptance of R-04 already recorded this at owner level |
| Custodian named; access granted and logged | **retained** as a named prerequisite (H-1) — currently **absent** |
| Sealing, content-addressed manifest, append-only ledger, labels held by custodian | **retained** (H-3) |
| One-shot opening and recorded-deviation rule | **retained** (H-8) |
| Quarantine checks (`require_clear`, no override) | **retained**, already implemented and fail-closed |

Consequence: R-04 no longer appears as an approval gate in the dependency sequence, and it is not
a reason to describe holdout work as unauthorized. The custody chain remains fully in place, and
H-1 still cannot begin without a named custodian.

### 16.3 G4 wording correction

No G5 entry condition in this record or in `G5_CRITICAL_PATH_RECONCILIATION.md` §10 names G4.
G5 can be prepared and executed while G4 is FAIL; what G4 FAIL prevents is **claiming** a G5 PASS
under the cumulative acceptance rule. Any text implying G4 blocks G5 *execution* is wrong and is
corrected in the affected documents (`G5_HOLDOUT_FEASIBILITY_REPORT.md` §8,
`ACCEPTANCE_MATRIX.md` G5 row). G4 remains FAIL; U-01 remains OPEN; Wave 4 remains BLOCKED.

---

## 17. Owner approval of the D-14 design decisions (2026-11-29)

**Status: OD-D14-1 … OD-D14-6 OWNER-APPROVED on 2026-11-29, with the exact scope proposed in
§16.1 preserved.** This section records the approval. It does not freeze H-0, does not freeze the
preregistration, and does not authorise reservation, sealing or opening.

| ID | Approved decision (exact scope) | Status |
|---|---|---|
| OD-D14-1 | Primary eligibility floor = **≥ 3 protocol-listed frames** per confirmatory sequence | **OWNER-APPROVED** |
| OD-D14-2 | Pre-declared sensitivity population = **≥ 6 protocol-listed frames**, reported alongside the primary analysis; it does not redefine the primary estimand | **OWNER-APPROVED** |
| OD-D14-3 | **Exclude** the ten `set_lists_manyview_test_0` sequences from the confirmatory population and preserve them as a documented protocol reserve; admission requires a recorded protocol-mixing decision | **OWNER-APPROVED** |
| OD-D14-4 | **Retain all ten categories** (apple, banana, bottle, bowl, cake, cup, donut, orange, sandwich, vase); no category removed for feasibility | **OWNER-APPROVED** |
| OD-D14-5 | **Reopen** D-14's n = 100–200 / 10–20-per-category requirement; permit unequal per-category counts constrained by (i) post-audit clean capacity, (ii) all ten categories represented, (iii) development-only paired per-sequence AP50 variability, (iv) a prospective power calculation under S-02 / S-09 Rule A | **OWNER-APPROVED** |
| OD-D14-6 | **Explicit stop condition:** if capacity cannot achieve the preregistered power, report the achievable MDE or obtain a separately authorised source; no margin reduction, no α change, no category drop, no many-view admission | **OWNER-APPROVED** |

**What the approval changes.** The amended D-14 wording in `G5_D14_DESIGN_AMENDMENT.md` §A.2 is
now the approved design. H-0 may be frozen once the owner signs the freeze artifact
(`G5_H0_FREEZE_CANDIDATE.json`, root `fab2fa6bd5c1489f1bb948b8d192c4d02ea2e5171ae743fe9d5dcf85da1c7aad`,
status `FREEZE_CANDIDATE_PENDING_OWNER_SIGNATURE`). The three-frame floor and the many-view
reserve are now design facts, not proposals.

**What the approval does not change.** S-02, S-03, S-09, the +0.10 margin (D-02), the near-duplicate
thresholds, the ten-category set's statistical definition, ADR-016, `g5-eval-v2`, the evaluator hash,
H-2a and the final preregistration are **unchanged and unfrozen**. No reservation, sealing, auditing
or opening is authorised by this approval; a named custodian is still required for H-1. No model is
trained or calibrated. D-11 (uCO3D) remains **NOT approved** and is a fallback only.

**Statistical note recorded with the approval, not a change to it.** The 2026-11-29 closure study
(`G5_D14_POWER_CLOSURE_RESULTS.md`) measures the approved gate's operating characteristics: type-I
at the boundary is about 0.061 at the metadata pool and about 0.10 at per-category n = 3; the LCB
reaches nominal coverage near n ≈ 10 per category. These are properties of the approved design, not
reasons to alter α, the margin, the estimand or the category set. They inform the H-7 sample-size
choice and the H-0 constraint that the binding categories must not be starved.

### 17.1 R-04 — reclassification approved (separate record)

**OWNER-APPROVED 2026-11-29, recorded separately from the six design decisions.** The
institutional-authorization aspect of R-04 is covered by the professor permission for non-commercial
academic research on CO3D v2 and is not a critical-path approval gate. The substantive custody and
integrity controls remain fully in force as named prerequisites: custodian appointment, content-
addressed sealing, append-only access ledger, one-shot opening, recorded-deviation policy and
fail-closed quarantine checks. **No custodian is named**, so H-1 cannot start. Removing the
administrative framing does not remove or weaken any control.

### 17.1a D-10 / R-03 — training and calibration scope approved (separate record)

**OWNER-APPROVED 2026-11-29, recorded separately from the D-14 design decisions.** The approved
scope is exactly:

1. Training the RHAN detection head on the approved development **training** split.
2. Training the formally selected comparator under the approved experimental protocol.
3. Fitting post-hoc calibration using **validation data only**.
4. Creating new **versioned and content-addressed** checkpoints with recorded provenance.
5. Preserving all previously frozen checkpoints **without modification**.

**Hard limits stated in the approval:** no confirmatory holdout image, annotation, mask or outcome
may be used for training, calibration, model selection or tuning. The approval authorises scope
only. **Actual training and calibration must wait until H-4 confirms the holdout is properly
sealed.** D-10 does not authorise bypassing any remaining technical prerequisite: H-0 signature, a
named custodian, H-1/H-2/H-3/H-4, a frozen mask-to-box rule, frozen dev split manifests, the
comparator decision, and the operational `model_training` authorization record. The operation
remains fail-closed on those items.

### 17.2 G4 / G5 wording correction approved (separate record)

**OWNER-APPROVED 2026-11-29, recorded separately.** G4 FAIL blocks *claiming* a G5 PASS under the
cumulative acceptance rule; it does **not** block preparing or executing G5. The correction is a
documentation fix already applied to `ACCEPTANCE_MATRIX.md` and
`G5_HOLDOUT_FEASIBILITY_REPORT.md` §8, and restated in `G5_CRITICAL_PATH_RECONCILIATION.md` §14.
**G4 remains FAIL; U-01 remains OPEN; Wave 4 remains BLOCKED.**

---

## Provenance

- Owner decision memo, 2026-11-28 (this record transcribes it).
- Owner approval of OD-D14-1 … OD-D14-6, R-04 reclassification and the G4/G5 correction, 2026-11-29
  (recorded in §17; approval text is the owner's instruction, not inferred here).
- `14_VALIDATION/G5_D14_DESIGN_AMENDMENT.md` (proposed D-14 amendment; not approved).
- `G5_OWNER_DECISION_PACKAGE.md` §1 (proposal text), §2 (authorization scope), §3–§4 (source and
  power context).
- `G5_V2_EVALUATION_SEMANTICS_DECISIONS.md` §1–§12 (measurements and reference tests).
- `G5_CRITICAL_PATH_RECONCILIATION.md` (gate order H-0…H-9).
- `G5_AGGREGATION_ESTIMAND_RECONCILIATION.md` (estimand arithmetic).
