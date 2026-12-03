# ADR-016 — G5-v1 Scope Reconciliation and Normative Reallocation

**Status:** Proposed — partially approved (D-02, D-03, D-04, D-05, D-06, D-07, D-08, D-09, D-12, D-13, D-15 approved by project owner on 2026-11-27; D-01, D-10, D-11, D-14 pending supervisor/institutional authorization)
**Decision identifiers:** Owner-level approvals are D-01…D-15 (reconciliation §11,
unchanged). ADR-016 internal provisions are sub-identified under their parent
owner decision (e.g. D-02a, D-09a) — see Section "Decision identifier cross-reference".
No ADR-internal identifier is an additional approval item beyond D-01…D-15.
**Authority class:** Architecture (normative scope; does not change FL-RBPF or runtime contracts)
**Evidence status:** Specification-only; no model trained, no artifact fitted, no test partition opened
**Date:** 2026-11-27
**Supersedes:** none (amends the G5 contract `g5-eval-v1` scope; does not supersede prior ADRs)
**Predecessor documents:** `14_VALIDATION/WAVE_03_G5_CLOSURE_PROPOSAL.md` (C2), `14_VALIDATION/WAVE_03_G5_SCOPE_RECONCILIATION.md`
**Related open issues:** U-01 (OPEN), U-10 (OPEN)

---

## Context

The Wave 3 G5 closure proposal (`WAVE_03_G5_CLOSURE_PROPOSAL.md`) proposed a
G5 evaluation contract (`g5-eval-v1`) covering visual localization, box/mask
quality, category accuracy, color accuracy, visibility macro-F1, existence
accuracy, box/mask/geometry calibration, and entity association. A subsequent
reconciliation audit (`WAVE_03_G5_SCOPE_RECONCILIATION.md`) identified 13 open
contradictions (C-01…C-13) and 15 decisions requiring approval (D-01…D-15).

The root cause is a scope mismatch: the archived source authority (v0.4 §24)
defines G5 as a **real-data visual perception gate** covering only two
capabilities — visual localization and reliability/calibration — while the
closure proposal and the G5 contract additionally propose mask/box/category/
visibility/existence thresholds that are not source requirements. Several of
those additional capabilities belong to other gates (G4, G6, G7, G8) or have
no supervision source at all.

This ADR records the formal reallocation so that the G5 scope is coherent and
non-contradictory before any data acquisition, training, or evaluation.

## Source authority basis

1. **Archived authority (verified):** `00_PROJECT_CHARTER/SOURCE_AUTHORITY/verbatim/RHAN_FULL_VISION_ARCHITECTURE_v0.4_source.txt`,
   70,078 bytes, SHA-256 `d11c4869…ab54b9`. U-01 remains OPEN because
   Amendments 1.2 and 1.3 are missing; v0.4 and Amendment 1.1 are archived
   and byte-verified.
2. **Unregistered dossier (unverified):** `rhan-system-architecture-specification/RHAN_FULL_VISION_ARCHITECTURE/24_VALIDATION_AND_ACCEPTANCE_CRITERIA.md`
   (part of the 46-file "RHAN-Core 1.0" tree). Not listed in `ARCHIVE_INDEX.json`;
   no provenance or byte-verification. Cited for provenance comparison only.
   No target appearing only in this dossier (including "P2: Mean mask IoU ≥ 0.80")
   is treated as normative.

Consequence: the archived v0.4 §24 specifies visual localization only as
"AP50 ≥ 0.70 on an appropriately annotated initial domain, or a preregistered
baseline-relative gate if the label set differs." It specifies **no mask IoU
threshold at all**.

## Decision

### D-0. G5-v1 scope (normative)

G5-v1 is a **real-data visual perception gate** covering exactly two
capabilities from archived v0.4 §24:

1. **Visual localization** — AP50 ≥ 0.70 on an appropriately annotated initial
   domain, **or** a preregistered baseline-relative gate when the label set
   differs (as it does for the constructed single-object CO3D domain).
2. **Reliability / calibration** — ECE ≤ 0.05, Brier better than prior-only
   reference, with subgroup reporting.

No other §24 capability is evaluated under G5-v1. Every other capability is
either already scoped to another gate or is deferred with documented justification.

### D-0a. Reliability / calibration scope for G5-v1 (resolves I-2)

Calibration in G5-v1 applies to the **detection factor (objectness) only**. No
other factor (category, color, visibility, existence, geometry) is calibrated or
reported as a calibrated G5-v1 result. Deferred factors remain uncalibrated and
are recorded as such (D-4, D-5, D-6, D-7).

**Prediction head and score.** The calibrated score is the objectness logit /
probability emitted by the objectness head (defined in `visual-ontology-v1` and
`rhan_atlas/perception/heads.py`) for a candidate detection on a held-out frame.
Calibration is applied to this score only; it is not applied to category logits,
color logits, visibility logits, or any derived composite.

**Binary correctness target.** For each candidate detection, the binary target is
`1` if the detection is a true positive under the detection matching protocol
below (predicted box matches a ground-truth box of the same category at IoU ≥
0.50), and `0` otherwise (false positive, or a ground-truth box with no matching
prediction counts as a missed detection — see below). The target is derived from
the mask-derived box targets of the constructed single-object detection domain;
it is not an existence label.

**Detection matching protocol.** One-to-one greedy matching by IoU descending
between predicted boxes and ground-truth boxes, restricted to the same category,
with an IoU threshold of 0.50. A predicted box may match at most one
ground-truth box and vice versa. Predictions below a confidence floor are not
pre-filtered before matching; the full ranked list is used so that ECE reflects
the model's stated confidence.

**Treatment of false positives and missed detections.**
- **False positive** (prediction with no matched ground truth): included in the
calibration population with target `0` and the predicted score. This is where
over-confidence is measured.
- **Missed detection** (ground-truth box with no matching prediction): **not**
inserted as a synthetic row with score 0 / target 1, because that would conflate
detection confidence with existence. Instead, missed detections are reported
separately as a detection-recall statistic and contribute to AP50. Calibration
is computed only over emitted predictions. This is the operational form of the
non-conflation rule in D-6 and §3 of `g5-eval-v1`.
- **Duplicate predictions** matched to the same ground truth after the first are
treated as false positives.

**Population semantics (normative).**
- A detection candidate is **positive** when it matches a valid ground-truth box
  of the same category at IoU ≥ 0.50 under the one-to-one matching rule of D-0a
  ("Detection matching protocol").
- **Duplicate detections** (predictions matched to an already-matched ground
  truth) and **unmatched proposals** (predictions with no matched ground truth)
  are **negatives**.
- **Missed ground-truth objects** affect detection recall and AP50; they do not
  enter the calibration population.
- Missed objects **do not** receive fabricated objectness scores and do **not**
  become `entity_present = 0`. This is the operational form of the
  non-conflation rule in D-6.
- The calibration evaluation population is **fixed before evaluation**; no row
  may be added, removed, or relabeled after the holdout is opened.
- The prior-only Brier baseline uses the **same evaluation population**, with a
  prior estimated on the validation split (or another non-test source) **without
  test leakage**.

**Evaluation population.** The held-out, sequence-disjoint, untouched population
defined in D-10 (not the exposed Stage 1B/1C partition). Calibration artifacts
are fitted on the validation split only (per `g5-eval-v1` §5) and evaluated once
on this population. Sequence is the sampling unit for uncertainty; frames within
a sequence are not independent.

**Sequence-level aggregation.** Per-sequence calibration metrics (ECE, Brier,
NLL) are computed from the pooled predictions of that sequence, then aggregated
across sequences by unweighted mean of per-sequence values (each sequence counts
once). Bootstrap uncertainty is at the sequence level (1,000 resamples). A
stratum with too few sequences is reported as underpowered, not pooled at frame
level.

**Prior-only baseline.** The prior-only reference is the marginal detection rate
(fraction of candidate slots that are true positives) on the validation split,
expressed as a constant probability for every candidate. Brier and NLL of this
constant are computed on the held-out population and compared against the
model's calibrated scores. "Better than prior-only" requires the model's Brier
(and, where reported, NLL) to be strictly lower with a 95% sequence-level
bootstrap interval for the difference excluding zero.

**Explicit non-extension.** Objectness is detection confidence, not entity
existence. A missed detection is not `entity_present = 0` without a calibrated
detection-probability and visibility model. G5-v1 calibration claims do not
extend to category, color, visibility, or existence factors. ECE/Brier/NLL for
those factors, if ever reported, require their own supervision sources and their
own ADRs and are not part of G5-v1 pass criteria.

### D-1. Normative reallocation of §24 capabilities to gates

| # | v0.4 §24 capability | Source target | Intended gate | In G5-v1? | Rationale | Source citation |
|---|---|---|---|---|---|---|
| 1 | Visual localization | AP50 ≥ 0.70 or baseline-relative | **G5** | Yes | Core real-data perception metric | v0.4 §24 (archived, byte-verified); `g5-eval-v1` §4; recon §1.1 row 1; closure proposal §2.4 |
| 2 | Entity association | IDF1 ≥ 0.80 | **Deferred** (G6/G7 or dedicated visual-association gate) | No | Requires identity-labeled multi-object sequences and an association surface; CO3D has no instance IDs and is single-object per sequence | v0.4 §24; recon §1.1 row 2, §1.2; closure proposal §3.1; `g5-eval-v1` §3 (omitted, gap C-01) |
| 3 | Multiview geometry | Median reprojection ≤ 2% image diagonal | **G5 candidate (conditional)** | No (unless banana admitted with manifest + preregistered gate) | Pose exists only for banana (378 frames); not available for apple/bottle | v0.4 §24; recon §1.1 row 3, §1.2, §4.3; closure proposal §3.4 (C-08) |
| 4 | Exact canonical duplicate | Bitwise-identical deterministic state | **G1/G2** (structural) | No | Property tests; out of G5 scope | v0.4 §24; recon §1.1 row 4; `ACCEPTANCE_MATRIX.md` G1/G2 |
| 5 | Certified untrusted evidence | Posterior unchanged within 1e-7 | **G1/G2** (structural) | No | Scope/certificate-specific property tests | v0.4 §24; recon §1.1 row 5; `ACCEPTANCE_MATRIX.md` G1 |
| 6 | Dependence handling | ≥5% relative NLL improvement | **G7/G8** (calibration/dependence) | No | Controlled acquisitions or approved labeled groups | v0.4 §24; recon §1.1 row 6; `PROBABILISTIC_VALIDATION.md` V-04 |
| 7 | Complementary evidence | Joint improves proper score over best single modality | **G7/G8** (multimodal) | No | Paired modality ablation on held-out cases | v0.4 §24; recon §1.1 row 7; closure proposal §6 |
| 8 | Reliability/calibration | ECE ≤ 0.05, Brier better than prior-only | **G5** | Yes | Factor calibration on real data (detection factor only; see D-0a) | v0.4 §24; `g5-eval-v1` §4,§5; recon §1.1 row 8; D-0a (I-2) |
| 9 | Conflict preservation | Conflict record; no forced collapse | **G6/G7** (inference) | No | Controlled contradictory-evidence tests | v0.4 §24; recon §1.1 row 9; C3 ADR §2 (G6-S excludes real-data claims) |
| 10 | Known reference posterior | Mean KL ≤ 0.05 nats | **G4** (synthetic exact reference) | No | Already G4 scope; "not extrapolated to ordinary images" | v0.4 §24; recon §1.1 row 10, §1.2; `ACCEPTANCE_MATRIX.md` G4; D-17 |
| 11 | Belief revision | Strengthen/weakens/preserves/revises on trajectories | **G6/G7** (inference) | No | Sequential controlled test suite | v0.4 §24; recon §1.1 row 11; C3 ADR §2 |
| 12 | Prediction | Better proper score than persistence; calibrated coverage | **G7/G8** | No | Distributional forecast evaluation | v0.4 §24; recon §1.1 row 12; `PROBABILISTIC_VALIDATION.md` V-06 |
| 13 | Active perception | ≥10% reduction in Bayes risk at matched cost | **G8** | No | Approved simulator or controlled acquisition | v0.4 §24; recon §1.1 row 13; `ACCEPTANCE_MATRIX.md` G8 |
| 14 | Adaptive computation | Same risk target with lower mean compute | **G8** | No | Cost–risk Pareto evaluation | v0.4 §24; recon §1.1 row 14; `ACCEPTANCE_MATRIX.md` G8 |
| 15 | Generalization | Reported on held-out sequences/identities/categories/domains | **Cross-cutting** | Partially (bootstrap) | Applies to every gate; not a separate G5 metric | v0.4 §24; recon §1.1 row 15; `g5-eval-v1` §7 |

### D-2. Detection gate choice (D-02)

The CO3D development domain is single-object and constructed; the label set
differs from a real detection benchmark. Therefore the **preregistered
baseline-relative gate** is the appropriate framing for G5-v1 detection, not
absolute AP50 ≥ 0.70. The absolute target remains the source default and may
be used if the evaluation population is upgraded to a real multi-object
detection benchmark under a future ADR.

Decision: adopt the **preregistered baseline-relative gate** for G5-v1,
with the absolute AP50 ≥ 0.70 retained as the aspirational target for any
future real-detection evaluation.

**Approval status:** Approved by project owner (D-02) on 2026-11-27. The value
and framing are frozen as approved; the preregistration artifact must still be
created and hashed before any test access (`g5-eval-v1` §5).

### D-2a. Baseline-relative AP50 gate — preregistration specification (resolves I-1)

D-2 adopts the preregistered baseline-relative gate for G5-v1 detection. This
sub-decision fixes the statistical content of that gate so that it is
falsifiable and cannot be silently weakened. No margin or sample size is invented
here; where the evidence is insufficient, the value is left as an unresolved
owner decision (see below). Pilot estimates are distinguished from confirmatory
requirements throughout.

**Comparator baseline (exact definition required).** "Prior-only detector" and
"untrained detector" are not equivalent and must not be conflated:
- A **prior-only detector** predicts from training-set statistics (e.g. a fixed
  box at the marginal location/scale and a constant objectness prior) and
  contains no learned image features.
- An **untrained detector** has a randomly initialized head (and possibly a
  frozen backbone) and emits image-conditioned proposals that are effectively
  arbitrary.

**Primary comparator (designated):** the **prior-only detector** — the
marginal, image-independent reference defined in `g5-eval-v1` §6 ("Detection-only
baseline for objectness and box localization"), reporting AP50 on the held-out
population. It is the primary comparator because it is deterministic,
reproducible, independent of training stochasticity, and matches the
"prior-only reference" wording of the source target.

**Optional negative control (retained, not gating):** the **untrained detector**
— backbone frozen, detection head randomly initialized and trained only on the
development split's negatives (or left untrained), reporting AP50 on the same
held-out population. It is reported as a negative control to demonstrate that
the candidate exceeds a non-degenerate but uninformative detector. It does not
gate the pass and is not the primary comparator.

The preregistration must specify, for whichever comparator is used as primary:
(i) checkpoint or algorithm (code hash plus weights hash, or a deterministic
algorithm specification); (ii) exact outputs (box coordinates, objectness
score, category); (iii) preprocessing version (`preprocess-v1-518-rgb-imagenet`);
(iv) matching procedure (IoU 0.50, one-to-one, same category, per D-0a);
(v) evaluation configuration (confidence handling, NMS, any score thresholding,
AP computation library and version). Both comparators, if reported, must be
evaluated on the identical held-out population and preprocessing so that Δ is
comparable. The baseline is not a human-level or external-benchmark reference.

**Metric and comparison direction.** Metric: AP50 on the constructed
single-object detection domain (IoU ≥ 0.50, one-to-one matching per D-0a).
Direction: candidate must be **superior** to the comparator (higher AP50), not
non-inferior, because the source target is AP50 ≥ 0.70 and the constructed
domain is a degraded setting; a non-inferiority framing would allow a result
below the source target to pass. Superiority is the conservative reading of
"or a preregistered baseline-relative gate if the label set differs."

**Superiority formulation.** Let Δ = AP50_candidate − AP50_comparator on the
held-out population. Pass requires the lower bound of the 95% paired
sequence-level bootstrap confidence interval for Δ to exceed the margin M
(Δ_L > M). A point estimate alone is insufficient; a component is not credited
from a point estimate without an uncertainty interval (`g5-eval-v1` §7).

**Margin M.** M is a **minimum practically meaningful improvement** over the
comparator, not a statistical artifact. Proposed: M = +0.10 AP50 (absolute).
Justification: the source target AP50 ≥ 0.70 is 0.20 above a random
single-object baseline expected near 0.50; requiring at least half of that gap
(0.10) prevents a pass on noise while remaining achievable in principle on the
constructed domain. **Margin status (post-approval).** The owner approved M = +0.10 AP50 (D-02,
2026-11-27). The value is thereby fixed as an owner decision; it is still not
frozen until it is recorded (with its justification) in the preregistration
artifact before test access, and it may not be revised after observing results.
If a different M is ever desired, a new preregistration must be frozen before
any test access; post-hoc margin changes remain prohibited. The +0.10 value is
not derived from data.

A pilot may inform the margin and the sample size, but only as exploratory
input; the margin used in the confirmatory evaluation must be the frozen
preregistered value, and a margin informed by pilot data must be frozen in a
new preregistration before test access. The +0.10 value is a proposal requiring
owner approval (D-02), not a value adopted by this ADR merely because it
appears here.

**Sequence-level paired uncertainty.**
- Sampling unit: sequence, not frame (`g5-eval-v1` §7).
- Paired design: the same held-out sequences are evaluated under both candidate
  and comparator; the difference is computed per sequence.
- Interval: 95% percentile bootstrap over 1,000 paired sequence-level resamples,
  reporting the CI for Δ. Holm correction is not applied at the gate level (it
  is a dossier-level procedure, unverified); multiple comparisons across ablations
  are reported with uncorrected intervals and labeled as such.
- Strata with too few sequences are reported as underpowered, not pooled at
  frame level.

**Sample size and power.** No frozen sample size exists. The Forge estimate
(≈1,300 independent source sequences for a 1 pp margin) is REPORTED/UNVERIFIED
(ADR-014) and is not adopted. ADR-014 planning discipline applies: independent
source sequence as sampling unit; predeclared margin; freeze the calculation
before the confirmatory experiment.
- **Pilot (exploratory, not confirmatory):** a pilot on the exposed Stage 1B/1C
  partition (or a bounded development subset) may be used to estimate the
  sequence-level variance of Δ and the comparator's AP50. Pilot results are
  labeled exploratory and may not freeze the sample size, select models, or claim
  a pass.
- **Confirmatory requirement:** a frozen power calculation supplying every
  ADR-014 input (significance level, target power, true difference under the
  alternative, sequence-level variance/discordance, paired design, test
  procedure, allocation, clustering adjustment, exclusion rule, equation and
  version) before the holdout is opened. Until that calculation exists, the
  required sample size is **unresolved** and the gate cannot be claimed as
  adequately powered. This is an explicit owner decision (D-09) tracked under
  ADR-014, not a value invented by this ADR.

**Preregistration artifact and freeze.**
1. A single preregistration record (analogous to `stage1d_preregistration_v1`)
   must be created and hashed before any test access, containing: comparator
   definition and code hash; metric definition; matching protocol (IoU 0.50);
   margin M (frozen value); uncertainty method and resample count (1,000);
   sample-size calculation with all ADR-014 inputs; holdout population definition
   and its construction rule; exclusion list of exposed sequences; artifact
   hashes (checkpoint, ontology version, preprocessing version).
2. The record's SHA-256 is recorded in the manifest and the record is treated as
   immutable. No refitting, threshold adjustment, or margin change after opening
   test (`g5-eval-v1` §5).
3. The baseline-relative gate is reported as a paired comparison on the
   untouched holdout only. Describing an exposed partition as a fresh holdout is
   prohibited (D-10).

**Unresolved owner decision.** The exact margin M and the confirmatory sample
size cannot be frozen by this ADR: M requires owner approval (D-02) and the
sample size requires the ADR-014 inputs, which are not located (Forge artifact
missing). Both are recorded as unresolved owner decisions, not invented values.
Until they are frozen, G5-v1 detection remains a scope definition with a
falsifiable structure but no frozen numerical pass criterion beyond the source
AP50 ≥ 0.70 (which is retained as the aspirational absolute target).

### D-3. Mask mean IoU (D-03, C-02)

The archived v0.4 §24 specifies **no mask IoU threshold**. The value 0.80
appears only in the unregistered RHAN-Core 1.0 dossier (P2) and as IDF1 ≥ 0.80
for entity association (a different capability). The value 0.40 appears in the
G5 threshold proposal (`g5-threshold-proposal-v1`) as a project-level proposal.

Decision: **drop mask mean IoU from the G5-v1 pass criteria.** Mask IoU may be
reported as a descriptive diagnostic metric but cannot gate a pass. If a mask
IoU threshold is desired in a future version, it must be ratified by a
separate ADR with provenance (including a decision on whether to archive the
unregistered dossier byte-for-byte under U-01 closure).

### D-4. Color family (D-04, C-04)

Color is in the ontology (`visual-ontology-v1`) and has a head, but has no
labels anywhere and is not a source requirement.

Decision: **keep color in ontology v1 as an unsupported capability**, reported
as uncalibrated. Do not include color accuracy in G5-v1 pass criteria. Color
may be moved to a future ontology version under a separate ADR.

### D-5. Real visibility (D-05, C-05)

Real visibility is synthetic-only; no 4-class ground truth exists.

Decision: **keep visibility synthetic-only** and report it as such. Visibility
macro-F1 ≥ 0.50 is removed from G5-v1 pass criteria. Real visibility requires
funded annotation and a separate ADR before it can gate a pass.

### D-6. Existence / detection-probability model (D-06, C-06)

The ontology prohibits compiling `entity_present` without an existence model,
but no labels and no model exist.

Decision: **defer the existence/detection-probability model out of G5-v1.**
The ontology constraint is acknowledged; `entity_present` compilation remains
blocked until an existence model with labels is available. This is recorded as
a known limitation, not a silent omission.

Restatement (non-conflation, verbatim from `g5-eval-v1` §3): **Objectness is
not an existence target. Objectness is detection confidence, not entity
existence. A missed detection is not `entity_present = 0` without the required
detection-probability and visibility model.** No camera, tracking, reliability,
dependence, or color labels are fabricated. A detection score, however well
calibrated, does not by itself constitute an existence probability; compiling
`entity_present` requires the deferred detection-probability and visibility
model (D-6) and is blocked until that model exists with labels. This
restatement is normative for G5-v1 and must be preserved in G5-v2 and in any
factor compiler change.

### D-7. Entity association IDF1 ≥ 0.80 (D-07, C-01)

CO3D has no instance IDs and is single-object per sequence; evaluation is
impossible on this data.

Decision: **defer entity association to a later gate** (G6/G7 or a dedicated
visual-association gate) with its own supervision source. It is removed from
G5-v1 scope with documented justification. No silent omission.

### D-8. Multiview geometry (D-08, C-01)

Pose exists only for banana (378 frames).

Decision: **multiview geometry is a conditional G5 candidate only.** It may be
included if (a) banana is admitted to the G5 population under D-01 (internal
provision D-9), and
(b) a gate is preregistered before evaluation. Otherwise deferred.

### D-9. Banana admission (D-01, D-10)

Banana has annotation archives (mask paths, pose, depth) but no manifest, no
content-hash record, no authorization, and its test sequences are exposed.

Decision: **banana may enter the G5 development population only if all three
conditions are met:**
1. A banana manifest with content hashes and a sequence-disjoint split is
   created and verified.
2. Data-use authorization for banana development sequences is explicitly
   recorded (supervisor/institutional approval, non-commercial confirmation,
   approved storage, approved subset/size, no-redistribution confirmation,
   compute/storage budget approval).
3. The Stage 1 "model training: not authorized" gate is superseded by a
   recorded approval.

Even then, banana test sequences (10 sequences, 58 frames) are exposed by
Stage 1B/1C and cannot support confirmatory evaluation.

### D-10. Confirmatory holdout (D-14, C-12)

The Stage 1B/1C test partition (30 sequences, 185 frames) is exposed by prior
evaluation and supports exploratory/descriptive analysis only.

Decision: **confirmatory G5 evaluation requires a newly constructed,
sequence-disjoint, untouched population.** Smallest valid sources, in order
of increasing cost:

1. Unused banana sequences (≈20 sequences, small, unverified; requires
   manifest + authorization).
2. Unused upstream CO3D sequences (moderate acquisition; bounded subset with
   fresh holdout split).
3. uCO3D (largest scope, best diversity; requires ADR for new dataset,
   ontology version, manifest, class vocabulary).

No previously exposed observation may be described as a fresh independent
holdout.

### D-11. Mask-link justification (D-15, C-01, C-02)

CO3D's sequence-level category label can be treated as an object-level
category label only where the single annotated object is identified by a
valid mask/box (closure proposal §3.1). No masks exist locally for apple/bottle;
banana masks exist upstream but not locally.

Decision: **do not amend the §3.1 justification to permit sequence-level
category supervision without a mask link.** Category supervision requires mask
acquisition first. This is the conservative option; the alternative (amending
the justification) would require an explicit ADR and is deferred.

### D-12. Continuous calibration (C-09)

The calibration protocol requires continuous (Gaussian NLL/coverage)
calibration for box/mask/geometry, but the code only supports categorical
artifacts (`UNCALIBRATED_CONTINUOUS`).

Decision: **implement continuous calibration code as a prerequisite** before
any box/mask/geometry calibration claim. This is a code change with its own
verification, not a scope decision. It is required for Strategy 2 but not for
G5-v1 scope definition.

### D-13. Detection evaluator (C-10)

No detection/box/mask metric implementation exists in the repository.

Decision: **implement and verify a detection evaluator** (AP50, IoU) as a
prerequisite before any G5 metric claim. Required for Strategy 1/2 but not for
scope definition.

### D-14. Sample-size plan (D-09, C-11)

The Forge 1 pp estimate (≈1,300) is REPORTED/UNVERIFIED; no pilot or power
calculation exists.

Decision: **adopt ADR-014's planning discipline** (independent source sequence
as sampling unit; predeclared non-inferiority margin; freeze calculation
before confirmatory experiment). The Forge estimate remains reported/unverified.
A Wave 3 pilot + frozen power calculation is required before any confirmatory
claim.

### D-15. Provenance of the unregistered dossier (D-13, C-02, C-07)

The unregistered RHAN-Core 1.0 dossier differs materially from archived v0.4
(claims hierarchy C0–C5, P1–P5, E/W/A/G IDs, 95% paired bootstrap over
sequences clustered by object id, Holm correction, ≥10,000 replicates).

Decision: **do not cite the unregistered dossier as authority.** Either
(a) archive it byte-for-byte and complete the clause comparison (closing U-01),
or (b) remove all citations to it from RHAN-ATLAS documents, including the
0.80 mask IoU reference. This ADR chooses option (b) as the default; option
(a) requires supplying Amendments 1.2/1.3 and is tracked under U-01.

### D-16. uCO3D and COCO/Argoverse 2 (D-11, D-12)

- **uCO3D:** CC BY 4.0, ~170,000 videos, ~1,070 categories, segmentation yes.
  Preserves the object-centric, sequence-level, mask-supervised character.
  Held as a **future option** (Strategy 3). Requires an ADR (new dataset, new
  ontology version, new manifest, new class vocabulary) and authorization
  before any acquisition.
- **COCO and Argoverse 2:** would require normative amendments to the evaluation
  unit or domain. **Confirmed out of scope for G5-v1.** Not recommended.

### D-17. Known-reference-posterior KL (C-01)

Mean KL to valid reference ≤ 0.05 nats is already the scope of **G4**
(synthetic exact-reference evaluation: 1,000 T=1 / 200 T=2 cases, median
posterior KL). It is a filter/inference metric, not a real-data perception
metric.

Decision: **known-reference-posterior KL remains G4 scope.** It must not be
re-run as a G5 real-data claim. No change to G4.

### D-17a. G6-S / G6-R separation (resolves I-5)

Deferred real-data capabilities (entity association, conflict preservation,
belief revision, prediction, active perception, adaptive computation,
dependence handling, complementary evidence, multiview geometry where deferred)
map to **G6-R** (real-data vertical slice), which is blocked on G5 and remains
NOT RUN. They are **not** covered by **G6-S** (synthetic acceptance, C3 ADR),
which is restricted to the synthetic inference machinery only: G3 UKF agreement,
G4 FL-RBPF agreement, checkpoint resume equivalence, fixed-lag smoothing
marginal agreement, and MH rejuvenation sanity, all on controlled synthetic
data against independent references. G6-S does not cover any real-data detection,
factor, or calibration claim, any threshold requiring trained perception heads,
or any claim about color, visibility, or existence probabilities on real data
(C3 ADR §2). No deferred real-data capability may be reported as validated by
G6-S, and G6-S must not be cited as evidence for a deferred capability. G6-R
remains the only track that could validate those capabilities, and it remains
blocked on G5.

## Decision identifier cross-reference (resolves I-6)

**Owner-level identifiers (approval items, unchanged from reconciliation §11):**
D-01…D-15. These are the only identifiers on which project-owner/supervisor
approval is requested. ADR-016 does not introduce additional approval items.

**ADR-016 internal provisions** are sub-identified under their parent owner
decision. An internal provision refines or implements an owner decision; it is
not a separate approval item. Where an internal provision has no owner-level
counterpart, it is an ADR-internal clarification or prerequisite and is marked
"internal only."

| Owner decision (recon §11) | Topic | ADR-016 internal provision(s) |
|---|---|---|
| D-01 | Banana admission (manifest + authorization + training-approval supersession) | D-9 (conditions 1–3) |
| D-02 | Detection gate: absolute AP50 ≥ 0.70 vs preregistered baseline-relative | D-0 (scope, detection part), D-2 (gate choice), D-2a (preregistration spec, I-1) |
| D-03 | Mask mean IoU: ratify 0.40 / ratify 0.80 with provenance / drop from G5-v1 | D-3 |
| D-04 | Color: keep unsupported in ontology v1 vs move to future version | D-4 |
| D-05 | Real visibility: keep synthetic-only vs fund annotation | D-5 |
| D-06 | Existence/detection-probability model: in or out of G5-v1 | D-6 (incl. non-conflation restatement, I-4) |
| D-07 | Entity association IDF1: evaluate on CO3D (impossible) or defer | D-7; D-1 table row 2; D-17a |
| D-08 | Multiview geometry: banana-only gate or defer | D-8; D-1 table row 3 |
| D-09 | Sample-size plan: adopt or replace Forge 1 pp estimate | D-14; D-2a (sample-size/power subsection) |
| D-10 | Head-training authorization: supersede Stage 1 "not authorized" gate | D-9 (condition 3); D-10 (holdout, condition on training) |
| D-11 | uCO3D as future primary dataset (ADR needed) | D-16 (first bullet) |
| D-12 | COCO/Argoverse 2: confirm out of scope | D-16 (second bullet) |
| D-13 | Provenance of unregistered dossier: archive byte-for-byte or remove citations | D-15 |
| D-14 | Confirmatory holdout source: unused banana / upstream CO3D / uCO3D | D-10 |
| D-15 | Amend or preserve §3.1 mask-link justification | D-11 |

**ADR-internal provisions without an owner-level counterpart (clarifications /
prerequisites, not approval items):**

| Internal provision | Role |
|---|---|
| D-0 | Umbrella scope statement (G5-v1 = detection + calibration); individual capabilities map to D-02…D-08 |
| D-1 | Reallocation table (15 capabilities → gates); supports D-07, D-08, D-17 |
| D-12 | Continuous (Gaussian NLL/coverage) calibration code prerequisite (C-09) |
| D-13 | Detection evaluator (AP50, IoU) prerequisite (C-10) |
| D-17 | Known-reference-posterior KL remains G4 scope (no owner decision; G4 clarification) |
| D-0a | Calibration scope (detection factor only) — refines D-0/D-02 (I-2) |
| D-2a | Baseline-relative gate preregistration (I-1) |
| D-17a | G6-S/G6-R separation (I-5) |

No identifier in this ADR supersedes or replaces D-01…D-15. The header's
"D-01…D-15" approval reference is accurate.

## Review of owner-level decisions (D-01…D-15)

The fifteen owner-level decisions are reviewed individually below, in the
priority order proposed in the pre-approval review. **None is approved by this
ADR; all remain pending owner/supervisor approval.** "Architectural" means the
decision is within the ADR-016 scope and can be resolved by the project owner
on architectural grounds. "Supervisor / institutional" means the decision
requires authorization (data use, training authorization, acquisition approval)
that this ADR cannot grant; such decisions remain pending until the appropriate
authorization exists.

### Priority 1 — AP50 comparison and statistical design

- **D-02 (Detection gate: absolute AP50 ≥ 0.70 vs. preregistered
  baseline-relative).** Architectural. **APPROVED by project owner on
  2026-11-27:** preregistered baseline-relative gate adopted (D-2, D-2a) with
  the absolute target retained as aspirational; margin M frozen at +0.10 AP50.
  Superiority framing retained. Preregistration artifact still to be created and
  hashed before test access.
- **D-09 (Sample-size plan: adopt or replace Forge 1 pp estimate).**
  Architectural / planning. **APPROVED by project owner on 2026-11-27:** ADR-014
  planning discipline adopted (D-14, D-2a). The Forge estimate (≈1,300) remains
  REPORTED/UNVERIFIED; no frozen sample size exists yet. Requires a pilot and a
  frozen power calculation supplying all ADR-014 inputs before any confirmatory
  claim.

### Priority 2 — Data admission, authorization, and confirmatory holdout

- **D-01 (Banana admission).** Supervisor / institutional. Requires a banana
  manifest with content hashes and a sequence-disjoint split, recorded data-use
  authorization (non-commercial confirmation, approved storage/subset, no
  redistribution, compute/storage budget), and supersession of the Stage 1
  "model training: not authorized" gate (D-9 conditions 1–3). Cannot be granted
  by this ADR.
- **D-10 (Head-training authorization).** Supervisor / institutional.
  Supersedes the Stage 1 "not authorized" gate (D-9 condition 3, D-10). No
  training may begin until recorded approval exists.
- **D-14 (Confirmatory holdout source).** Supervisor / institutional for any
  acquisition. The exposed Stage 1B/1C partition (30 sequences, 185 frames) is
  not a fresh holdout. Smallest valid sources, in increasing cost: unused banana
  sequences (≈20, unverified), unused upstream CO3D sequences (bounded subset),
  uCO3D (requires its own ADR). A genuinely untouched, sequence-disjoint
  population must be constructed before any confirmatory claim.

### Priority 3 — Mask threshold provenance and annotation relationship

- **D-03 (Mask mean IoU).** Architectural. **APPROVED by project owner on
  2026-11-27:** drop from G5-v1 pass criteria (D-3); 0.80 not a verified source
  requirement. Mask IoU remains a descriptive diagnostic; any future threshold
  requires a separate ADR with provenance.
- **D-15 (§3.1 mask-link justification).** Architectural. **APPROVED by
  project owner on 2026-11-27:** preserve the conservative option (D-11); no
  amendment permitting sequence-level category supervision without a mask link.
  Category supervision requires mask acquisition first.

### Priority 4 — Deferred visual capabilities

- **D-04 (Color).** Architectural. **APPROVED by project owner on
  2026-11-27:** keep unsupported in ontology v1 (D-4); reported as uncalibrated;
  not in G5-v1 pass criteria.
- **D-05 (Real visibility).** Architectural. **APPROVED by project owner on
  2026-11-27:** keep synthetic-only (D-5); real visibility requires funded
  annotation and a separate ADR.
- **D-06 (Existence / detection-probability model).** Architectural.
  **APPROVED by project owner on 2026-11-27:** defer out of G5-v1 (D-6) with
  the objectness≠existence non-conflation restatement; `entity_present`
  compilation remains blocked.
- **D-07 (Entity association IDF1).** Architectural. **APPROVED by project
  owner on 2026-11-27:** defer to a later gate (D-7, D-17a); CO3D has no
  instance IDs.
- **D-08 (Multiview geometry).** Architectural / conditional. **APPROVED by
  project owner on 2026-11-27:** conditional candidate only (D-8), dependent on
  D-01 admission and a preregistered gate.

### Priority 5 — Future datasets and source provenance

- **D-11 (uCO3D as future primary dataset).** Supervisor / institutional for
  acquisition. ADR-016 holds it as a future option requiring its own ADR, new
  ontology version, manifest, class vocabulary, and authorization (D-16).
- **D-12 (COCO / Argoverse 2).** Architectural. **APPROVED by project owner
  on 2026-11-27:** confirm out of scope for G5-v1 (D-16); would require
  normative amendments to the evaluation unit or domain.
- **D-13 (Provenance of the unregistered dossier).** Architectural default.
  **APPROVED by project owner on 2026-11-27:** option (b) — remove citations
  (D-15); keeps U-01 OPEN. Option (a) remains available only if Amendments
  1.2/1.3 are supplied.

**Approval rule:** decisions marked supervisor / institutional remain pending
until the appropriate authorization exists; they are not granted by ADR-016
approval alone. Decisions marked architectural may be resolved by the project
owner, but the margin M, the confirmatory sample size, and any data-use or
training authorization remain explicit unresolved owner decisions until frozen.

## Consequences

1. **G5-v1 scope is reduced to two capabilities:** visual localization
   (baseline-relative gate) and reliability/calibration (ECE/Brier). This is
   the smallest coherent scope that matches the archived source authority.

2. **Six capabilities are explicitly deferred** with documented justification:
   entity association, multiview geometry (conditional), color, real
   visibility, existence/detection-probability, and mask IoU (as a pass
   criterion). None is silently omitted.

3. **G5 remains NOT RUN.** No model trained, no calibration artifact fitted,
   no frozen threshold, no untouched holdout, no detection evaluator, no metric
   code. This ADR defines scope only; it does not advance G5.

4. **U-01 remains OPEN.** Amendments 1.2/1.3 are still missing. This ADR does
   not close U-01 and does not claim to.

5. **Wave 4 remains blocked** on G3 PASS, G4 PASS, and G5 PASS.

6. **All 16 architectural ambitions are retained** (see Section 10 of the
   reconciliation document). No ambition is dropped, reduced, or marked
   complete.

7. **The G5 contract (`g5-eval-v1`) must be amended** to reflect this scope
   before any evaluation. The amendment is a documentation change, not a
   threshold change; no threshold is relaxed or tightened by this ADR.

## Rejected alternatives

- **Strategy 1 (G5 on permitted data only, as originally scoped):** Not
  achievable — every component requiring a mask link is blocked by the
  absence of locally available masks, and the detection evaluator does not
  exist.
- **Strategy 2 (acquisition first):** Requires approval and storage; cannot
  proceed until scope is frozen. Held as the recommended second step.
- **Strategy 3 (uCO3D as primary dataset):** Best long-term candidate but
  does not resolve unsupported capabilities; requires an ADR. Held as
  future option.
- **Treating 0.80 mask IoU as normative:** Not a verified source requirement;
  appears only in an unregistered dossier.
- **Amending §3.1 to permit sequence-level category supervision without
  masks:** Deferred; would weaken the mask-link justification without
  evidence.
- **Describing the Stage 1B/1C test partition as a fresh holdout:** Prohibited
  by the Stage 1C verdict and source verification discipline.
- **Starting Wave 4:** Blocked on G3/G4/G5 PASS.

## Implementation prerequisites (not scope decisions)

The following must be completed before any G5 metric claim, in addition to
the scope decisions above:

1. Implement and verify a detection evaluator (AP50, IoU, mask IoU diagnostic).
2. Implement continuous (Gaussian NLL/coverage) calibration code.
3. Acquire mask PNGs/archives for development sequences (if Strategy 2
   approved).
4. Create a banana manifest with content hashes and sequence-disjoint split
   (if banana admitted).
5. Record data-use authorization for any new acquisition.
6. Construct a genuinely untouched, sequence-disjoint holdout population.
7. Freeze all artifacts before opening the holdout.

## Provenance and open issue

- Predecessor: `14_VALIDATION/WAVE_03_G5_SCOPE_RECONCILIATION.md` (2026-11-27).
- C2 closure proposal: `14_VALIDATION/WAVE_03_G5_CLOSURE_PROPOSAL.md`.
- G5 contract: `14_VALIDATION/WAVE_03_G5_EVALUATION.md` (`g5-eval-v1`).
- Archived authority: v0.4 §24 (byte-verified).
- Unregistered dossier: cited for provenance comparison only (C-02, C-07).
- U-01: **OPEN** (Amendments 1.2/1.3 missing).
- U-10: **OPEN** (Forge versioned-hash semantics absent).
- No commit made. No threshold changed. No model trained. G5 remains NOT RUN.