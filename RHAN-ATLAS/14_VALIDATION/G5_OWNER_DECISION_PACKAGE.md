# G5 Owner Decision Package

**Status:** DECISION PACKAGE ONLY — **NO DECISION APPROVED BY THIS DOCUMENT** · **G5 NOT RUN** ·
**G4 FAIL (unchanged)** · **U-01 OPEN** · **Wave 4 BLOCKED** · **ADR-016 PROPOSED** ·
**`g5-eval-v2` DRAFT** · **All 16 ambitions remain committed** · **Nothing frozen**
**Date:** 2026-11-27
**Predecessors:** `G5_CRITICAL_PATH_RECONCILIATION.md`, `G5_V2_EVALUATION_SEMANTICS_DECISIONS.md`,
`G5_AGGREGATION_ESTIMAND_RECONCILIATION.md`, `G5_DATA_USE_CONFLICT_ADJUDICATION.md`,
`G5_D14_SOURCE_INDEPENDENCE_ASSESSMENT.md`, `G5_QUARANTINE_CONTAMINATION_REPORT.md`,
`G5_EXTERNAL_AUTHORIZATION_AUDIT.md`
**Reference code (all non-normative):** `rhan_atlas/evaluation/{ap_conventions,acceptance,power,aggregation}.py`,
`rhan_atlas/data/exposure.py`, `rhan_atlas/governance/authorization.py`

> **RECORDING NOTE (2026-11-28).** The owner has now decided S-01 … S-11 and accepted R-01 … R-04.
> The authoritative record is `G5_OWNER_DECISION_RECORD_2026-11-28.md`. This package is retained as
> the proposal text it was; where a decision refined a proposal — notably the S-04 matching rule and
> the S-06 calibration semantics — the decision record governs. The package's status line describes
> the state at drafting and is intentionally not rewritten.

This document collects every remaining decision into one answerable package. As drafted, it approved
nothing, recorded nothing, and changed no status; its §1 items are now decided in
`G5_OWNER_DECISION_RECORD_2026-11-28.md`. Each item names the exact proposed decision, what the code
currently does, the scientific consequence, the alternatives, the recommended option, whether the
approval is reversible, and its dependencies. Where a value is unknown it is left unknown; no number
is invented to make the gate look easier to pass.

---

## 0. Global state (unchanged by this document)

| Item | Status |
|---|---|
| G5 | NOT RUN |
| G4 | FAIL (measured, unchanged) |
| U-01 | OPEN (Amendments 1.2/1.3 missing) |
| Wave 4 | BLOCKED |
| ADR-016 | PROPOSED, partially approved (D-02…D-09, D-12, D-13, D-15 approved; D-01, D-10, D-11, D-14 pending) |
| `g5-eval-v2` | DRAFT (nothing normative) |
| Acceptance thresholds | Unchanged (M = +0.10 approved D-02; not frozen) |
| All 16 ambitions | Committed |
| Training / acquisition / holdout opening / commit | None performed |

---

## 1. Owner decisions S-01 … S-11

Each row is a **candidate** decision. None is approved. Reversibility is assessed as of this
document: a decision becomes effectively irreversible only once it is frozen in a preregistration
artifact and the holdout is opened.

### S-01 — AP integration convention

- **Exact proposed decision:** adopt **VOC 2010+ all-point interpolated AP** as the single AP
  integration convention, applied identically to candidate and comparator, named in `g5-eval-v2`
  §3.2 and ADR-016 D-2a, with the implementation code hash in the preregistration; report
  eleven-point and 101-point as diagnostics only.
- **Current implementation behaviour:** `rhan_atlas/evaluation/detection.py:203-272` (`ap50`) sorts
  predictions by score descending (index tie-break), maximises precision right-to-left, integrates
  `Σ (Δrecall × interpolated precision)` from recall 0 — the all-point convention.
  `ap_conventions.ap_all_point` reproduces it to machine precision.
- **Scientific consequences:** the convention changes absolute AP50 by ~1.1 pp on the illustrative
  fixture (all-point 0.4633; eleven-point 0.4740; 101-point 0.4659) — one ninth of the margin. The
  bias does not cancel in ΔAP50 because it is non-linear in curve shape, and it changes the meaning
  of any comparison to the aspirational absolute AP50 ≥ 0.70.
- **Alternatives:** eleven-point (VOC 2007), 101-point (COCO-style), or leaving the convention
  unnamed (current contract gap).
- **Recommended option:** all-point (VOC 2010+), as above.
- **Reversible?** Yes, until frozen; after freeze it is immutable except via a recorded deviation
  and a new preregistration.
- **Dependencies:** blocks `g5-eval-v2` §3.2 normative text and the preregistration; independent of
  S-02…S-11 except that S-02's estimand is computed from AP values produced under S-01.

### S-02 — AP aggregation and the estimand (pay particular attention)

- **Exact proposed decision:** primary gate statistic = **category-balanced macro of per-sequence
  AP50** (mean of per-sequence AP50 within category, then unweighted mean over categories); pooled,
  frame-macro and plain sequence-mean reported as diagnostics; pooled AP is **not** the gate
  statistic. Estimand: expected AP50 for a category drawn uniformly from the evaluated categories
  and a sequence drawn uniformly from that category's evaluated sequences.
- **Current implementation behaviour:** two unreconciled statistics exist — `ap50`
  (`detection.py:203-272`) pools all frames into one PR curve per category then macro-averages over
  categories present in GT (pooled); `sequence_ap50` (`detection.py:274-289`) returns one AP per
  sequence and `paired_sequence_bootstrap` (`bootstrap.py:14`) resamples those. `g5-eval-v2` §3.2
  names a pooled quantity while §3.6 names a sequence unit. `aggregation.py` (non-normative)
  implements all four candidates with `TIE_MODE="group"`.
- **Scientific consequences:** on the illustrative fixture the spread between pooled (0.4633) and
  sequence mean (0.6612) is **0.1979 — ~2× the margin**; pooled-vs-category-balanced is 0.0770.
  On Fixture B the same predictions flip PASS/FAIL at margin 0.15 depending on aggregation
  (pooled 0.200 PASS; sequence mean 0.0667 FAIL). The aggregation choice is worth more than the
  margin; it must be fixed before any run. It also determines that the paired bootstrap has a clean
  unit (one AP per sequence per category).
- **Alternatives:** pooled category-macro AP; unweighted mean over sequences; micro/global pooled AP;
  per-category AP50 as the gate; sequence mean with unequal category counts.
- **Recommended option:** category-balanced macro of per-sequence AP50 (alternative 3), per
  `G5_AGGREGATION_ESTIMAND_RECONCILIATION.md` §5.
- **Reversible?** Yes until frozen; effectively irreversible once the holdout is opened under a
  frozen rule.
- **Dependencies:** S-01 (AP convention feeds the values); S-03 (GT-free exclusion); S-09 (acceptance
  rule consumes Δ of this estimand); S-10 (power inputs use this endpoint); D-14 (category set must
  be fixed before freeze). Blocks the gate statistic, bootstrap interpretation and power inputs.

### S-03 — Empty ground truth, empty sequences, empty populations

- **Exact proposed decision:** **exclude GT-free sequences from the AP estimand** (policy
  "undefined/excluded"); report their count and identifiers; require zero GT-free sequences in the
  confirmatory population, treating any occurrence as a data-integrity failure rather than a score;
  categories with no GT excluded from the macro and reported; an entirely empty population is an
  evaluation error, not AP = 0.
- **Current implementation behaviour:** `ap50` returns 1.0 when no GT and no prediction, 0.0 when no
  GT but ≥1 prediction (`detection.py:203-212`); `sequence_ap50` retains GT-free sequences;
  categories with no GT skipped in the macro; empty population returns 0.0.
- **Scientific consequences:** a GT-free sequence moves the 19-sequence mean by 0.037 depending on
  whether the model emitted anything — the sign of the bias tracks the quantity under evaluation. A
  vacuous 1.0 credit is not a localization measurement. Exclusion makes the estimand honest.
- **Alternatives:** vacuous 1.0 (current); zero; fail closed.
- **Recommended option:** undefined/excluded, with zero required in confirmatory population.
- **Reversible?** Yes until frozen.
- **Dependencies:** S-06 (calibration side of the same GT-free question); S-02 (exclusion rule feeds
  the estimand); feeds the exclusion rule in the preregistration.

### S-04 — Deterministic tie-breaking

- **Exact proposed decision:** **tied-threshold evaluation** for the PR curve plus matching
  tie-break on `(IoU descending, score descending, canonical candidate_id ascending)`; implement in
  `match_detections` and `ap50`; re-run the full evaluator audit suite.
- **Current implementation behaviour:** matching pairs sorted by `(-IoU, -score, prediction index,
  ground-truth index)` (`detection.py:169-176`); PR curve ordered by `(-score, index)`
  (`detection.py:238`). Deterministic given caller ordering but not invariant to it.
- **Scientific consequences:** a hand-computed two-GT case shows 0.500 vs 0.250 AP depending on
  input order — a 0.25 swing, 2.5× the margin, purely from ordering. Tied-threshold evaluation
  gives 0.250 in both orders. Ties are common with a 64-query head and quantised scores.
- **Alternatives:** index tie-break (current); canonical-identifier tie-break; random/jittered
  (rejected — fabricates ranking).
- **Recommended option:** tied-threshold + canonical-id matching tie-break.
- **Reversible?** Yes until frozen; requires implementation change so not done without approval.
- **Dependencies:** S-01 (AP convention); requires re-running the 33 independent audit tests plus a
  new invariance property test.

### S-05 — Candidate population for detection calibration (pay particular attention)

- **Exact proposed decision:** **all 64 emitted queries per frame**, no confidence threshold and no
  NMS before either AP or calibration, for both candidate and comparator; record per-frame candidate
  count and require it to equal 64 as a preregistered integrity check; report a high-confidence
  slice as a labelled diagnostic only.
- **Current implementation behaviour:** `detection_calibration_labels` and
  `evaluate_detection_calibration` operate on whatever candidate list the caller supplies; no
  filtering, no NMS, no knowledge of query count. `ap50` likewise ranks the supplied list. Selection
  happens upstream and is invisible to the evaluator.
- **Scientific consequences:** filtering removes the low-confidence region where miscalibration is
  measured, so ECE looks better by construction (constructed case: ECE ≈ 0.29 over all candidates
  vs 0.05 after filtering at 0.5). AP50 rises for the same reason. The ECE gate then tests the
  filter, not the model. A post-hoc threshold cannot be preregistered honestly.
- **Alternatives:** fixed top-k (e.g. 10); confidence-thresholded subset; two populations
  (calibration all, AP top-k — comparability problem).
- **Recommended option:** all 64 queries, no threshold/NMS, count verified.
- **Reversible?** Yes until frozen; if the deployed head cannot emit all 64 for a held-out frame
  that is a model-contract change and must be recorded, not absorbed into the evaluator.
- **Dependencies:** S-06, S-07 (calibration population must be fixed before ECE is meaningful); feeds
  the preregistration.

### S-06 — Calibration empty-sequence, empty-GT and failure semantics

- **Exact proposed decision:** (1) inference failure or missing sequence record → **hard failure**,
  evaluation aborts, failure recorded, no metric reported, no imputation; (2) sequence emits no
  candidates → calibration undefined for that sequence, reported with identifier and count, excluded
  from the ECE mean, and the preregistration requires this count to be zero in the confirmatory
  population; (3) sequence has no valid GT but emits candidates → included in calibration as false
  positives, excluded from AP per S-03. Global metrics on an empty population remain `nan`, never
  converted to a pass.
- **Current implementation behaviour:** `_per_sequence_metrics` skips sequences with no predictions
  (`if not sp: continue`); unweighted mean over remaining sequences. No inference-failure path. A
  no-GT sequence contributes only if it emitted candidates. Global metrics on empty population return
  `nan`.
- **Scientific consequences:** skip vs contribute-0 vs undefined give different answers
  (per-sequence counts [10,10,0], values [0.30,0.20,0.00]: skip 0.250, contribute-0 0.0667,
  undefined None). "Contribute 0" turns a missing detection into a perfect calibration claim;
  silent skipping shrinks the bootstrap denominator so the interval describes a different
  population than the one reported.
- **Alternatives:** skip (current); contribute 0; aggregate undefined; abort (fail closed) — per
  situation table in `G5_V2_EVALUATION_SEMANTICS_DECISIONS.md` §6.
- **Recommended option:** the three separate rules above.
- **Reversible?** Yes until frozen.
- **Dependencies:** S-03, S-05; feeds the exclusion rule and the preregistration.

### S-07 — ECE acceptance: point estimate or upper confidence bound (pay particular attention)

- **Exact proposed decision:** primary gate = **point estimate ≤ 0.05** (source target verbatim),
  with the one-sided 95% upper bound **mandatory in the report** and an explicit
  "not demonstrated at 95%" flag whenever the bound exceeds 0.05. If the owner prefers the bound as
  the gate, that is a recorded deliberate tightening and the power plan must include the ECE
  endpoint (sample size = max over endpoints).
- **Current implementation behaviour:** point estimate only — 15 equal-width bins, last bin inclusive,
  count-weighted absolute accuracy–confidence gap (`detection_calibration.py:68-86`), unweighted
  mean of per-sequence ECE; `binary_ece_bins` reports all 15 bins; no uncertainty attached to the
  gate. `acceptance.ece_acceptance` implements both readings side by side, neither frozen.
- **Scientific consequences:** on the fixture, point ECE 0.3629 vs upper bound 0.4232 (6 pp wider).
  A constructed near-threshold case passes on the point (0.044) but fails on the bound. With
  ~20–60 sequences the bound is roughly 0.5–1.5× the point, so choosing the bound converts a
  borderline result into a fail and lengthens the required sequence count; choosing the point alone
  lets a model with true ECE 0.08 pass on a favourable draw.
- **Alternatives:** point ≤ 0.05 (current contract); one-sided 95% upper bound ≤ 0.05; two-tier
  (point gate + bound as stricter confirmatory condition).
- **Recommended option:** point ≤ 0.05 as gate, bound mandatory in report (option 1).
- **Reversible?** Yes until frozen; switching to option 2/3 is a recorded tightening, not a default.
- **Dependencies:** S-05, S-06 (population fixed first); if option 2/3 chosen, S-10 must size for
  the ECE endpoint too.

### S-08 — Brier acceptance and the direction of ΔBrier (pay particular attention)

- **Exact proposed decision:** keep the **two-sided 95% interval entirely below zero** as the primary
  gate (`delta_Brier = Brier_RHAN − Brier_prior`, negative is better), because it is the current
  written contract; report the one-sided bound as a labelled diagnostic; state the sign convention
  explicitly; require identical evaluation population and identical per-sequence pairing for both
  terms; require the prior-estimation population hash in the preregistration so leakage is
  auditable. A switch to the one-sided rule is a recorded relaxation.
- **Current implementation behaviour:** `binary_brier` = mean((score−target)²); per-sequence model and
  prior Brier computed and aggregated; `acceptance.brier_improvement` implements paired
  sequence-level decision with `delta_Brier = Brier_RHAN − Brier_prior`, two-sided and one-sided,
  neither frozen. `g5-eval-v2` §4.9 requires a 95% interval "excluding zero" (two-sided reading).
- **Scientific consequences:** on the fixture delta_Brier = −0.0063 with two-sided interval
  [−0.0917, +0.0870]: point better, interval not, so the gate fails under either interval rule and
  passes only under the point rule (which the contract already rejects). One-sided is never stricter
  than two-sided. The rules differ mainly near the boundary, where the gate operates.
- **Alternatives:** point estimate delta_Brier < 0; one-sided 95% upper bound < 0; two-sided 95%
  interval entirely below zero (current contract).
- **Recommended option:** two-sided (option 3), as above.
- **Reversible?** Yes until frozen; switching to one-sided is a recorded relaxation.
- **Dependencies:** S-05, S-06; ADR-016 D-0a (prior estimated without test leakage).

### S-09 — AP50 statistical interpretation (pay particular attention)

- **Exact proposed decision:** **Rule A**: pass requires `LCB95(Δ) > M` (lower bound of the 95%
  paired bootstrap CI for Δ exceeds the margin). Record the rule name in the serialized result
  (`ap50_acceptance_rule`) instead of hard-coding it; reject an unknown rule.
- **Current implementation behaviour:** `g5-eval-v2` §3.2 records interpretation (a);
  `G5EvaluationResult` hard-codes `passed = ci_lower > margin_m` without naming the rule.
  `acceptance.ap50_decision` implements both rules side by side.
- **Scientific consequences:** with Δ̂ = 0.118, LCB = 0.061, M = 0.10, rule A fails and rule B
  passes. Power consequence is larger than the decision consequence: rule A's planning gap is
  Δ_true − M, not Δ_true. For Δ_true = 0.20, M = 0.10, sd = 0.30, rule A needs **56** paired
  sequences where a margin-free design needs **14** (one-sided) / **18** (two-sided). Rule B is
  close to margin-free. A pass under B is compatible with a true improvement below M; a pass under A
  is not.
- **Alternatives:** Rule A (current); Rule B (Δ̂ ≥ M and LCB95(Δ) > 0).
- **Recommended option:** Rule A.
- **Reversible?** Yes until frozen.
- **Dependencies:** S-02 (estimand); S-10 (sample size); D-02 (margin approved, unfrozen).

### S-10 — Sample size, power and the planning inputs (pay particular attention)

- **Exact proposed decision:** **do not freeze n.** Sequence: (1) obtain mask supervision on
  permitted development sequences (blocked); (2) run a bounded, labelled-exploratory pilot to
  estimate sd of paired per-sequence ΔAP50 and the comparator's AP50; (3) compute n under the
  accepted rule (S-09) and estimand (S-02), taking the maximum over the AP50 endpoint and, if S-07
  chooses the bound, the ECE endpoint; (4) record every input in
  `14_VALIDATION/g5_power_planning_v1.inputs.json` and the preregistration; (5) freeze before any
  holdout access. Until step 5 the gate is not adequately powered and no sample-size claim may be
  made. Planning inputs: α, target power, sd source, exclusion rate, design effect are owner
  decisions; true Δ and sd come from permitted development data only.
- **Current implementation behaviour:** no frozen sample size, no pilot, no power calculation.
  `power.py` provides the arithmetic only (paired normal approximation, margin-based design,
  achieved power, MDE, clustering inflation, exclusion inflation), all `frozen: False`.
  `G5_POWER_INPUTS_SKELETON.json` lists required inputs, all null, with blockers.
- **Scientific consequences:** a methodological correction is required — ADR-014's table lists
  **discordance** (a paired binary McNemar input), but AP50 differences are continuous, so the
  planning input is the **standard deviation of paired per-sequence differences** (with the
  sequence-level design effect). The Stage 1D McNemar table must not be reused. Sample size scales
  as `1/(Δ_true − M)²`; the reported ≈1,300 sequences is not a usable planning input.
- **Alternatives:** freeze n at the sealed pool capacity and report an MDE instead (Option B); or
  any other owner-specified design.
- **Recommended option:** do not freeze n; pilot then frozen calculation (Option A). Option B is the
  fallback if the owner declines a pilot.
- **Reversible?** Yes until frozen; the pilot itself is exploratory and does not freeze anything.
- **Dependencies:** R-02 masks, R-03 training (D-10), R-04/H-4 sealing, S-02, S-09; blocked by
  B-02/B-03/B-04. Rejected inputs: Forge ≈1,300; Stage 1D McNemar discordance; anything from the
  confirmatory holdout.

### S-11 — Frame identity and provenance requirement

- **Exact proposed decision:** require a non-null `frame_id` on every candidate and ground truth and
  raise `ValueError` otherwise; record the authoritative `(sequence_id, frame_id)` pair in the
  result artifact.
- **Current implementation behaviour:** `_frame_key` (`detection.py:135-139`) groups by
  `(sequence_id, frame_id)` when `frame_id` present and by `sequence_id` alone when `None`, pooling
  every frame of a sequence into one matching group. `DetectionCandidate.frame_id` and
  `GroundTruth.frame_id` are optional.
- **Scientific consequences:** cross-frame matching silently inflates TP counts (one prediction can
  match several frames' boxes) and corrupts the calibration target. The failure is silent, which is
  the worst property for a confirmatory gate.
- **Alternatives:** pool by sequence when missing (current); synthesize a frame index (rejected —
  fabricates provenance).
- **Recommended option:** require `frame_id`, raise when missing.
- **Reversible?** Yes until frozen; arguably an implementation-conformance fix but changes failure
  behaviour, so presented for confirmation.
- **Dependencies:** S-01; requires a missing-`frame_id`-raises test and a regression test.

---

## 2. Authorization package (R-01 / R-02 and the M1 conflict)

### 2.1 Resolution of the M1 verbal approval vs. official register conflict

**The authoritative register governs; it says `pending`. The verbal record is retained as
attestation, not as authorization. Nothing requiring `data_use` may proceed until a written,
attributed record exists.**

- Record A — `research/stage1d_preregistration_closure_v1/data_use_approval_register.csv`:
  CO3D v2 → `pending` (programme status table).
- Record B — `research/stage1d_m1_final_closure_v2/verbal_approval_record.md`: institutional/
  professorial verbal approval, `CONFIRMED BY USER`, 2026-11-24, for non-commercial academic
  research on CO3D v2 "as previously described" (contemporaneous attestation; no approver names,
  no instrument).

**Why the register governs:**
1. It is the only source that assigns programme-level status; a status table is updated by a new
   attributed entry, not overridden by a narrative note.
2. The verbal record cannot satisfy the project's evidence standard — `rhan_atlas/governance/
   authorization.py` rejects `verbal` among placeholder evidence values (`none`, `implied`,
   `assumed`, `verbal`, `tbd`, `unknown`) and requires approver, role, date and scope on every
   granted record. This is a policy choice awaiting owner ratification, but it is the rule the
   project's tooling enforces.
3. Scope does not reach G5 even on the permissive reading: the verbal approval covers
   "non-commercial academic research on CO3D v2 as previously described"; it does not name mask/
   annotation acquisition, head training, a calibration fit, or a confirmatory evaluation, and
   supplies no storage location or byte budget.
4. A verbal approval can become valid **by being written down** — transcription with approver
   name, role, date, scope and instrument, entered in the register. That is R-01's ask.

**Fail-closed consequences (current state):** mask acquisition, training, holdout construction and
evaluation, publication of aggregate metrics are all BLOCKED. The M1 approval remains valid for
what it was used for (Stage 1D exploratory milestone); its scope does not stretch into G5.

### 2.2 Authorization categories and their separation

Six categories are tracked separately because they are granted by different instruments and one
never implies another:

| Category | Authorizes | Grants it |
|---|---|---|
| `data_use` | Using CO3D v2 (and any second dataset) for the stated research purpose | supervisor / institutional approver |
| `annotation_acquisition` | Downloading annotation/mask archives and storing them | supervisor + licence review |
| `model_training` | Training/fine-tuning detection heads; fitting calibration | supervisor (scope); compute/storage owner (budget) |
| `confirmatory_holdout` | Constructing, sealing and later accessing a confirmatory holdout | supervisor + custodian |
| `dataset_licensing` | Licence compliance (attribution, non-commercial, no redistribution) | dataset licence + project policy |
| `storage` | Approved storage location, retention, byte budget | supervisor / infrastructure owner |

A record is valid only if it states: approver name, approver role, UTC date, dataset/model subject,
non-empty scope of permitted activities, restrictions, and an evidence reference. Publication and
upload are **off** unless the record says otherwise. An absent record is a blocker; there is no
default grant.

### 2.3 R-01 — Development data-use and storage authorization (maps to D-01)

**Exact approval record needed:**
> I request authorization to use the CO3D v2 development sequences already acquired, plus any
> additional permitted development sequences, for the G5-v2 evaluation programme: constructing
> mask-derived box supervision, fitting calibration, and running one confirmatory evaluation on a
> sealed holdout. The purpose is non-commercial academic research, consistent with CC BY-NC 4.0.
>
> Please confirm: (1) the approving authority's name and role; (2) whether this covers a
> confirmatory evaluation on a held-out partition; (3) whether publication of aggregate metrics
> (no images, no derived artifacts) is permitted; (4) the approved storage location and byte budget
> for masks, manifests, checkpoints and the sealed holdout; (5) the retention period.
>
> This request does not ask for redistribution or upload rights.

- **Current status:** REQUEST — NOT GRANTED (`data_use` PARTIAL/CONFLICTED; `storage` PARTIAL,
  INSUFFICIENT; register `pending`).
- **Scientific consequences:** without it, no mask acquisition, no training, no holdout
  construction, no publication. With it, `data_use` and `storage` become granted records; D-01
  (banana admission) additionally requires a banana manifest and supersession of the Stage 1
  "not authorized" gate.
- **Dependencies:** D-01, D-14; must be reconciled with the register (E vs H) first.

### 2.4 R-02 — Annotation and mask acquisition authorization (required by approved D-15)

**Exact approval record needed:**
> I request authorization to download CO3D v2 per-frame annotations and masks for a frozen subset
> of development sequences, and to store them locally, in order to derive bounding boxes with a
> frozen mask-to-box rule. The derived boxes will be content-addressed and recorded as **derived**,
> distinct from native annotations. No images or masks will be redistributed.
>
> Please confirm: (1) approval to acquire annotation/mask archives under CC BY-NC 4.0; (2) the
> permitted subset size and byte budget; (3) the approved storage location and retention; (4)
> whether derived boxes may appear in aggregate form in the thesis/paper.

- **Current status:** NOT RECORDED (`annotation_acquisition`).
- **Scientific consequences:** no masks exist locally for apple/bottle today; banana has
  annotations but no masks. Without R-02 there is no supervision anywhere and no detection
  evaluator can be exercised on real data. With it, Stage 5 box derivation can begin.
- **Dependencies:** R-01 (storage, data use); D-15 (mask-link justification preserved, no
  sequence-level category supervision without a mask link).

### 2.5 R-03 — Model training authorization (maps to D-10)

**Exact approval record needed:**
> I request authorization to train detection heads and to fit post-hoc calibration on validation
> data only, for the G5-v2 programme. Training would not modify frozen Stage 1C checkpoints,
> would not touch the confirmatory holdout, and would produce artifacts with recorded hashes.
>
> Please confirm: (1) approval to train; (2) permitted compute envelope and wall-clock budget;
> (3) checkpoint retention and storage; (4) that calibration fitting is restricted to validation
> sequences; (5) that no test or holdout data may be used for training or model selection.

- **Current status:** DENIED / NOT RECORDED (`model_training`); C and F exclude training in
  writing.
- **Scientific consequences:** without it, no heads, no calibration, no pilot σ, no n. With it,
  Stage 8 training + calibration can run; the comparator must be trained and frozen under the
  same protocol so the paired comparison is fair.
- **Dependencies:** R-01, R-02; D-10.

### 2.6 R-04 — Confirmatory holdout authorization (maps to D-14)

**Exact approval record needed:**
> I request authorization to construct one sealed, sequence-disjoint, historically unexposed
> confirmatory holdout from an authorized source, with provenance hashes and access control, and
> to open it exactly once after the preregistration artifact is frozen.
>
> Please confirm: (1) the authorized source partitions and the exclusion of all 120 historically
> exposed sequences; (2) who is the custodian and how access is granted and logged; (3) that the
> holdout is single-use; (4) what happens if the first execution fails for infrastructure reasons
> (a recorded deviation, not a silent re-run).

- **Current status:** DENIED / NOT RECORDED (`confirmatory_holdout`); `sealed_test_manifest.json`
  reads `{"status": "not_constructed"}`.
- **Scientific consequences:** without it, no reservation, sealing, or opening. With it, H-0…H-9
  can proceed; the source must still be authorized (D-14 amended wording) and the near-duplicate
  audit must run before sealing.
- **Dependencies:** R-01 (storage); D-14 amended wording; custodian named.

### 2.7 What each decision would unblock (summary)

| Decision / request | Unblocks | Still blocked afterwards |
|---|---|---|
| R-01 (data use + storage) | banana admission manifest (with R-02/D-10); Stage 7 pilot inputs | training, holdout |
| R-02 (masks) | Stage 5 acquisition and box derivation; Stage 7 pilot inputs | training, holdout, freeze |
| R-03 / D-10 (training) | Stage 8 heads + calibration on validation | Stage 9 until freeze exists |
| R-04 / D-14 (holdout) | Stage 6 construction + sealing | Stage 9 until Stages 7–8 complete |
| D-11 (uCO3D) | nothing in G5-v2; requires its own ADR, ontology, manifest, vocabulary | all of G5-v2 remains CO3D-only |

No combination of D-01/D-10/D-11/D-14 and R-02 executes G5: Stage 9 additionally requires S-01…S-11
recorded, a frozen preregistration, a frozen sample size, and frozen model/calibration artifacts.

---

## 3. Confirmatory source feasibility (D-14)

### 3.1 Three numbers kept separate

| Number | Value | Status |
|---|---:|---|
| **Nominal candidate capacity** | 316 free upstream CO3D v2 test-split sequences (436 total test − 120 exposed), before near-duplicate exclusions | arithmetic on the recorded split manifest; no metadata fetched for this assessment |
| **Independently verified eligible sequences** | **0** | no audit, reservation or sealing has occurred; near-duplicate audit may only remove sequences |
| **Statistically sufficient evaluation population** | **unknown** | depends on pilot sd, chosen rule, and final n; no value frozen |

Do not conflate these: 316 is a ceiling, not an eligible count and not a sufficient count.

### 3.2 Category-level capacity (free test / free validation)

| Category | Upstream test | Exposed test | Free test | Free validation |
|---|---:|---:|---:|---:|
| apple | 50 | 20 | 30 | 40 |
| banana | 50 | 10 | 40 | 40 |
| bottle | 50 | 20 | 30 | 40 |
| bowl | 20 | 10 | **10** | 72 |
| cake | 48 | 10 | 38 | 38 |
| cup | 50 | 10 | 40 | 40 |
| donut | 28 | 10 | **18** | 18 |
| orange | 50 | 10 | 40 | 60 |
| sandwich | 40 | 10 | 30 | 30 |
| vase | 50 | 10 | 40 | 76 |
| **total** | **436** | **120** | **316** | **454** |

- Bowl (10) and donut (18) are the binding categories. Any near-duplicate exclusion reduces the
  pool; if any category falls below 10, a 10-category category-balanced estimand cannot be powered
  from CO3D test sequences alone and D-14 must be reopened **before training**.
- 316 is enough for a category-balanced design at n = 100–200 (10–20 per category). It is not
  enough for n = 300 at 10 categories.
- The 454 free validation-split sequences are a secondary pool; using them for confirmation sits
  awkwardly with the convention that this split exists for model selection, and would need an explicit
  owner decision and a note in the preregistration. Not recommended as primary.

### 3.3 Metadata and overlap checks still required

1. **Image-level near-duplicate audit** of every candidate against all 1,019 exposed sequences (plus
   banana if admitted), because CO3D has no object identity and cross-sequence same-object captures
   are proven (the apple pair `12_108_643`/`12_104_640` and the orange pair
   `120_14053_27893`/`120_14058_28338`). The audit may only remove sequences; it can never add or
   reorder them.
2. **Perceptual hashes + DINOv2 embeddings** at the frozen Stage 1C thresholds; only the verdict per
   sequence and the hash manifest leave the custodian. This step accesses holdout images but not
   annotations; it is recorded as an access event.
3. **Reservation by ID from upstream metadata only** (no images, masks, labels) before the audit;
   the reservation list, its hash, and the upstream set-list version are recorded.
4. **Seal**: content-addressed manifest, append-only access ledger, labels held by the custodian.
5. **Custody receipt**: pool hash, category counts, audit verdict, `require_clear` pass.
6. **Quarantine check** on every manifest build (`QuarantineRegistry.require_clear`); no override
   flag exists by design.

### 3.4 Candidate comparison

| Criterion | Fresh upstream CO3D v2 (test split) | uCO3D | New independent collection |
|---|---|---|---|
| Sequence overlap with the 1,019 | none by construction (different IDs) | unknown; no published disjointness | none by construction |
| Object/near-duplicate overlap | must be audited | must be audited; prior probability higher | none by construction |
| Annotation compatibility | same masks + poses as Stage 1C; same mask→box rule reusable | masks exist, but new format (mask video), new instance semantics | depends on own protocol |
| Licence | CC BY-NC 4.0, already reviewed | CC BY 4.0 — different regime; needs its own record | own consent/ethics route |
| Domain compatibility | identical capture protocol, camera, categories | 1,070 LVIS categories ⊃ CO3D's 50; turn-table videos; different capture/lighting protocol | identical if same protocol |
| Split construction | official per-sequence split, already recorded locally | set lists exist; sequence-disjoint split must be constructed | must be constructed |
| Storage | images + masks for ≤316 sequences, a few GB | 19.27 TB corpus (RGB 7.59, depth 9.69, GS 1.18); selective download of 10 categories feasible but unquantified | small |
| Custodian | requires appointment + sealing | same | same |
| Time to sealed pool | shortest | weeks to months | months |
| Verdict | **primary** | **fallback** | tertiary, out of scope |

### 3.5 uCO3D specifically

uCO3D (Meta AI, ~170,000 crowd-sourced turn-table videos, 1,070 LVIS categories, CC BY 4.0,
per-video masks/poses/depth/Gaussian splats) is a separate crawl, **not** a superset of CO3D. That
does not establish independence:

- CO3D's 50 categories are a subset of LVIS's 1,070, so category overlap is guaranteed.
- Both collections are crowd-sourced object scans; a contributor may have scanned the same object
  for both, and neither release publishes object-level identity.
- Dataset identity is **not** evidence of independent observations. Only an image-level
  near-duplicate audit can establish it, and only negatively (absence of a match at a stated
  threshold).

Additional blockers before uCO3D could serve as primary: a new ADR (licence is CC BY 4.0, not the
NC regime the programme's data-use record covers), an ontology mapping from 10 CO3D categories to
LVIS IDs, a storage budget for a selective download, and a new custodian arrangement. It requires
D-11, a new ADR, a licence record, and its own audit.

### 3.6 D-14 source recommendation

**Primary:** fresh upstream CO3D v2 **test-split** sequences not among the 1,019, reserved by ID
and sealed before any G5 training. **Fallback:** uCO3D, only under D-11, a new ADR, a licence
record and its own cross-dataset duplicate audit. **No local sequence is confirmatory-eligible.**

**Rejected:** local sequences (all exposed); unused local banana (none — 100 exposed); MVImgNet
(domain and access terms); synthetic/augmented data (not observations).

**Amended D-14 wording (required before reservation):**
> No locally acquired CO3D sequence is confirmatory-eligible. The holdout is drawn from fresh
> upstream CO3D v2 test-split sequences not among the 1,019 exposed sequences, reserved by a frozen
> canonical rule and sealed by a named custodian before G5 training begins. uCO3D is authorised
> only as a fallback under a separate ADR and licence record, after its own near-duplicate audit.

### 3.7 Holdout sealing and access sequence (H-0 … H-9)

| Gate | Action | Who | Precondition |
|---|---|---|---|
| H-0 | freeze the reservation rule (category-stratified, canonical-ID order, seal the whole surviving pool; evaluation set = first n) | owner, in preregistration | S-02 recorded; D-14 amended |
| H-1 | reserve by ID from upstream metadata only (no images, no labels) | custodian | R-04 granted; H-0 |
| H-2 | near-duplicate audit against the 1,019 (hash + embedding, frozen thresholds); only per-sequence verdicts leave the custodian | custodian | H-1 |
| H-3 | seal: content-addressed manifest, append-only access ledger, labels held by custodian | custodian | H-2 |
| H-4 | custody receipt: pool hash, category counts, audit verdict, `require_clear` pass | custodian + owner | H-3 |
| H-5 | training completes without any holdout access | — | H-4, D-10 |
| H-6 | pilot completes on development data only | — | H-5 |
| H-7 | preregistration frozen (n or MDE, estimand, margin, model hashes) | owner | H-6 |
| H-8 | **one** opening, logged, executed once | custodian | H-7 |
| H-9 | evaluation run once under the frozen plan; deviations recorded, never silently re-run | evaluator | H-8 |

Any access before H-8 other than H-1…H-4 is a protocol violation, recorded as such. The reservation
rule must be frozen **before training** so that development outcomes cannot influence holdout
selection.

---

## 4. Statistical viability

### 4.1 MDE ≈ 0.14 at n = 316 vs. the approved margin +0.10

Planning arithmetic under the frozen normal approximation, one-sided α = 0.05, power 0.80,
margin 0.10 (illustrative; not evidence):

| n sequences | MDE above margin, σ = 0.20 | σ = 0.30 |
|---:|---:|---:|
| 100 | 0.050 | 0.075 |
| 200 | 0.035 | 0.053 |
| 316 (full CO3D test pool) | 0.028 | 0.042 |

A full-pool design can only detect a true effect of roughly **0.14 or larger** if σ ≈ 0.30
(0.10 + 0.042). If the effect is smaller, the study reports a null — it does not report a trend.

- The **approved margin is +0.10 (D-02)** and is not reduced or weakened to fit the data. The MDE
  above is a planning quantity, not a change to the acceptance rule.
- The sample size scales as `1/(Δ_true − M)²`; for Δ_true = 0.20, M = 0.10, sd = 0.30, Rule A
  needs **56** paired sequences, whereas a margin-free design needs **14** (one-sided) / **18**
  (two-sided) — the margin alone accounts for 42 sequences.
- **Illustrative sensitivity (not a requirement):**

| Assumed true Δ | M | sd of paired Δ | Rule A sequences (1-sided α=.05, 80%) | Margin-free sequences |
|---|---|---|---|---|
| 0.20 | 0.10 | 0.20 | 25 | 8 |
| 0.20 | 0.10 | 0.30 | 56 | 18 |
| 0.20 | 0.10 | 0.40 | 99 | 32 |
| 0.30 | 0.10 | 0.30 | 14 | 8 |

- **Actual pilot data may be used only when authorized and available** (R-02, R-03, D-10). Until
  then all calculations are explicitly illustrative; no sample-size claim may be made. The
  confirmatory holdout may never be used for planning (that would destroy its confirmatory status).

### 4.2 If the proposed population is insufficient

If the audited, sealed pool has fewer than 10 sequences in any category, or the pilot implies n
larger than the pool, then:
- the estimand or the category set changes **by recorded decision, before opening**, never by
  quietly dropping a category after seeing its AP50;
- D-14 is reopened with uCO3D as the candidate, before training;
- alternatively the study reports an MDE under Option B rather than claiming power;
- the margin is not reduced and the acceptance rule is not weakened.

Additional independent observations would then be required from uCO3D (after its own audit) or a
new collection, with a new ADR, ontology version, manifest and vocabulary.

---

## 5. Historical integrity (preserved, not altered)

The following findings are recorded and must not be rewritten, deleted or silently superseded.
No historical manifest or experimental result is altered by this package.

1. **Stage 1B near-duplicate train/validation leakage.** `12_108_643` (train) and `12_104_640`
   (validation) are near-identical captures of the same object/session (dHash 0/1, pHash 0/2, MSE
   7.42/11.29). Stage 1B validation is therefore contaminated and **cannot be cited as clean
   model-selection evidence**; it is not a pilot or calibration source. Historical conclusion
   unchanged; reuse restricted.
2. **Sequence `12_104_640` in the Stage 1D pilot.** It was excluded from Stage 1C, then used in
   the pilot: 8 frames, 24 prediction rows (8 models × 3 seeds) inside the 12,000-row output.
   No feature cache or model artifact was fitted on the pilot rows (frozen-checkpoint inference
   only). **Violation of the pilot's own record; no documented exception exists**
   (`pilot_exceptions.csv` = 161 `archive_resolution` rows only). Failure mechanism:
   non-propagation plus an ID-only selection rule.
3. **Sequence `120_14058_28338` quarantine.** Overlapping capture of training sequence
   `120_14053_27893` (same archive, interleaved 8×8 frame matrix, dHash 0–7, correlation up to
   0.9988). Excluded by amendment VEA-2026-001, which **did** propagate (0 rows in frozen manifest,
   absent from pilot). Recorded as quarantined for future-manifest hygiene.
4. **The 1,019-sequence exposure classification.** All 1,019 exposed CO3D sequences / 8,545
   unique frames classified `DEVELOPMENT_EXPLORATORY`; 0 confirmatory-eligible; 2 quarantined.
   Machine-readable: `G5_SEQUENCE_EXPOSURE_CLASSIFICATION.json` (root
   `279520565da9d5bfd17e966a20117c0c3bbc73516a4879cf14ae48e2707e1ee0`) and
   `G5_QUARANTINE_REGISTRY.json` (root `2f23afcfa575944964950395c3c8b246c3f0f8c11c919defcceb7d519a387afd`).
5. **Quarantine enforcement.** `rhan_atlas/data/exposure.py`: `QuarantineRegistry` (append-only,
   content-addressed), `require_clear` (fails closed, no override flag), `SequenceExposure`
   (always `DEVELOPMENT_EXPLORATORY`), `confirmatory_eligibility` (four independent conditions).
   Tests: `tests/test_rhan_atlas_exposure_reconciliation.py` (14).

The quarantined sequences are forbidden in any future manifest. Historical artifacts are preserved
unchanged; the pilot's rows for `12_104_640` are flagged, not deleted.

---

## 6. Remaining dependencies (ordered)

1. Reconcile M1 verbal record with the register (E vs H) into a single CO3D data-use record.
2. Record S-01…S-11 in ADR-016 / successor decision record, with approver and date.
3. Grant R-01 (data use + storage) and R-02 (masks) with attributed records.
4. Amend D-14 wording; grant R-04 (holdout) and name a custodian.
5. Grant R-03 (training) / D-10.
6. Freeze D-14 reservation rule (H-0); reserve + audit + seal (H-1…H-4).
7. Train candidate + comparator, freeze calibration (H-5).
8. Power pilot on development data → n or Option B MDE (H-6).
9. Freeze preregistration (H-7).
10. Execute G5 once (H-8, H-9).

Steps 3–5 are concurrent-eligible; **5 must finish before 6**, and **6 must finish before 7**.

---

## 7. Exact decisions awaiting owner or institutional approval

### Institutional (cannot be granted by this ADR)

| ID | Decision | Required records |
|---|---|---|
| R-01 / D-01 | CO3D data use + storage (development, confirmatory, publication, retention) | attributed written record reconciled with the register |
| R-02 | Annotation/mask acquisition + storage | attributed written record (no owner-level ID; required by approved D-15) |
| R-03 / D-10 | Head training + calibration fitting on validation only | attributed written record + compute/storage budget |
| R-04 / D-14 | Confirmatory holdout source, reservation, sealing, one opening | attributed written record + custodian named |
| D-11 | uCO3D as future dataset | new ADR + licence record + ontology + manifest + vocabulary |

### Owner-level architectural (pending, not granted by this document)

S-01, S-02, S-03, S-04, S-05, S-06, S-07, S-08, S-09, S-10, S-11 (evaluation semantics);
D-01 (banana admission, additionally requires R-01/R-02/D-10); D-14 (amended wording);
plus the S-10 numerical inputs (α, target power, sd source, exclusion rate, design effect) and the
D-09 sample-size plan inputs.

### Already approved (not reopened here)

D-02 (margin M = +0.10), D-03, D-04, D-05, D-06, D-07, D-08, D-09, D-12, D-13, D-15.

---

## 8. What this package does not do

No data acquired, no model trained, no holdout constructed, reserved or opened, no label read, no
threshold changed, no historical record edited, no ADR-016/G5-v2/acceptance-matrix status changed,
no commit made. G5 remains NOT RUN. G4 remains FAIL. Wave 4 remains BLOCKED. All 16 ambitions
remain committed. This document is a decision package only; approval and recording are the owner's
and institution's actions.