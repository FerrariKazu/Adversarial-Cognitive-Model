# Wave 3 G5 Scope Reconciliation

**Status:** RECONCILIATION — **G5 still NOT RUN** · **Contract:** `g5-eval-v1` ·
**Threshold proposal:** `g5-threshold-proposal-v1` · **Date:** 2026-11-27
**Predecessor:** `WAVE_03_G5_CLOSURE_PROPOSAL.md` (C2 closure proposal, 2026-11-27)
**Scope:** Investigation and specification only. No G5 thresholds changed, no model
trained, no calibration artifact fitted, no excluded partition opened, no Wave 4
work started. G5 remains `NOT RUN`. No commit made.

This document reconciles the outstanding contradictions in the C2 closure
proposal and produces a decision-ready recommendation. It does not advance G5, does
not freeze any threshold, and does not amend the G5 contract or the acceptance
matrix. U-01 remains OPEN. All 16 architectural ambitions are retained
(Section 10).

---

## 0. Authority basis and its limits

Two documents in the repository contain a "§24 validation and acceptance
criteria" section. They are **not equivalent** and must not be conflated:

1. **Archived authority (verified):** `00_PROJECT_CHARTER/SOURCE_AUTHORITY/verbatim/RHAN_FULL_VISION_ARCHITECTURE_v0.4_source.txt`,
   70,078 bytes, SHA-256 `d11c4869…ab54b9`, byte-identical to the supplied
   reference. This is the accepted source authority. U-01 remains OPEN only
   because Amendments 1.2 and 1.3 are missing; v0.4 and Amendment 1.1 are
   archived and byte-verified.
2. **Unregistered dossier (unverified):** `rhan-system-architecture-specification/RHAN_FULL_VISION_ARCHITECTURE/24_VALIDATION_AND_ACCEPTANCE_CRITERIA.md`
   (part of the 46-file "RHAN-Core 1.0" tree). It is **not** listed in
   `ARCHIVE_INDEX.json`, has no recorded provenance or byte-verification, and
   `WAVE_04_READINESS_ASSESSMENT.md` §1 explicitly states it was **not** read as
   authority and was **not** used to close U-01.

Consequence for this reconciliation: any target that appears only in the
unregistered dossier (including the "P2: Mean mask IoU ≥ 0.80" line) is **not**
an accepted source requirement. It may be cited as a *candidate* target for a
future ADR, but it cannot be treated as normative, and it cannot override the
archived v0.4. The archived v0.4 §24 specifies visual localization only as
"AP50 ≥ 0.70 on an appropriately annotated initial domain, or a preregistered
baseline-relative gate if the label set differs"; it specifies **no mask IoU
threshold at all**.

Amendment 1.1 was checked and contains no §24 visual-perception target
modifications (it supersedes inference/model/training/visual-perception/runtime/
milestone/validation sections at document level, but no clause-level map exists;
U-01 remains OPEN).

---

## 1. Requirement-to-gate mapping (normative scope reconciliation)

### 1.1 Archived v0.4 §24 capability table → intended gate

Each row is a capability from `24_VALIDATION_AND_ACCEPTANCE_CRITERIA.md` in the
archived v0.4, with its verification column and the acceptance gate it belongs
to under the live RHAN-ATLAS gate scheme (G0–G9, `ACCEPTANCE_MATRIX.md`).

| # | v0.4 §24 capability | Source target | Verification (source) | Intended gate | In G5 contract? |
|---|---|---|---|---|---|
| 1 | Visual localization | AP50 ≥ 0.70, or preregistered baseline-relative gate if label set differs | Locked held-out sequences; category and condition breakdowns | **G5** (visual detection/factor thresholds on real data) | Yes (AP50) |
| 2 | Entity association | IDF1 ≥ 0.80, no material identity-collapse under occlusion/re-entry tests | Identity-labeled sequence evaluation | **Not G5** — requires identity-labeled multi-object sequences and an association surface; candidate G6/G7 or a dedicated visual-association gate | No (omitted) |
| 3 | Multiview geometry | Median reprojection error ≤ 2% of image diagonal where calibrated geometry labels exist | Held-out camera/view sequences | **G5 candidate (conditional)** — only where pose exists (banana, 378 frames); requires preregistration | No (omitted) |
| 4 | Exact canonical duplicate | Same canonical factor ledger, bitwise-identical deterministic state for duplicate replay; no additional evidence mass | Property tests across payload and event-ID cases | **G1/G2** (structural property tests) | No (out of G5 scope) |
| 5 | Certified untrusted evidence | Proposition posterior unchanged within 1e-7 when certified neutral factor inserted/removed | Scope- and certificate-specific property tests | **G1/G2** (structural) | No |
| 6 | Dependence handling | ≥5% relative NLL improvement over naïve independence on preregistered dependent split; ≤1% degradation on independent split | Controlled acquisitions or approved labeled groups | **G7/G8** (calibration/dependence) | No |
| 7 | Complementary evidence | Joint evidence improves held-out proper score over best single modality, CI excluding zero | Paired modality ablation on held-out cases | **G7/G8** (multimodal) | No |
| 8 | Reliability / calibration | ECE ≤ 0.05, Brier better than prior-only reference | Reliability diagrams, Brier/NLL, subgroup reporting | **G5** (factor calibration on real data) | Yes (ECE, Brier, NLL) |
| 9 | Conflict preservation | Strong validated opposing factors produce a conflict record; no forced single-mode collapse when posterior materially ambiguous | Controlled contradictory-evidence tests | **G6/G7** (inference-level, synthetic/real) | No |
| 10 | Known reference posterior | Mean KL to valid reference ≤ 0.05 nats on specified controlled benchmark, or stricter preregistered alternative | Exact-reference evaluation; not extrapolated to ordinary images | **G4** (synthetic exact reference) — already the G4 scope; not a real-data perception metric | No (G4 scope) |
| 11 | Belief revision | Correctly strengthens/weakens/preserves/revises belief on held-out trajectory cases; neutral evidence invariant | Sequential controlled test suite | **G6/G7** (inference) | No |
| 12 | Prediction | Better proper score than persistence at declared horizons; calibrated predictive coverage on held-out sequences | Distributional forecast evaluation | **G7/G8** | No |
| 13 | Active perception | ≥10% reduction in task Bayes risk at matched acquisition cost vs passive policy; no safety violation | Approved simulator or controlled acquisition test | **G8** | No |
| 14 | Adaptive computation | Same decision-risk target with lower mean compute or better risk at matched compute than fixed-budget | Cost–risk Pareto evaluation | **G8** | No |
| 15 | Generalization | Reported results on held-out sequences, identities, categories, domains, modalities where labels support the claim | Disjoint split design and uncertainty intervals | **Cross-cutting** (applies to every gate; not a separate G5 metric) | Partially (bootstrap) |

### 1.2 Resolution of the three specifically questioned items

- **Entity association (IDF1 ≥ 0.80):** Does **not** belong to G5-v1. The source places it as a visual capability gate, but evaluating it requires identity-labeled sequences and an association/inference surface that does not exist on CO3D (no instance IDs, single object per sequence). It is out of scope for G5-v1 and must be either (a) deferred to a later gate with its own supervision source, or (b) explicitly removed from the G5 scope by an ADR that records the deferral. It must not be silently omitted; the G5 contract currently omits it without justification, which is a documentation gap.
- **Multiview geometry (reprojection ≤ 2%):** Conditionally a G5 candidate. Pose exists only for banana (378 frames). It cannot be evaluated on apple/bottle. It requires a preregistered gate, a defined evaluation population, and a decision on whether banana-only evidence is acceptable. It does not belong to G5-v1 unless banana is admitted with a manifest and the gate is preregistered.
- **Known-reference-posterior KL (≤ 0.05 nats):** Does **not** belong to G5. It is already the scope of **G4** (synthetic exact-reference evaluation: 1,000 T=1 / 200 T=2 cases, median posterior KL). It is a filter/inference metric, not a real-data perception metric, and the source explicitly says it is "not extrapolated to ordinary images." It must not be re-run as a G5 real-data claim.

### 1.3 Conclusion of normative reconciliation

G5, as defined by the archived source authority, is a **real-data visual
perception gate** covering only (a) visual localization (AP50, or a preregistered
baseline-relative gate when the label set differs) and (b) reliability/calibration
(ECE ≤ 0.05, Brier better than prior-only). Every other §24 capability belongs
to G4 (synthetic reference), G6/G7 (inference, belief, conflict), or G8
(active/adaptive), or is cross-cutting. The current G5 contract (`g5-eval-v1`)
additionally proposes mask/box/category/visibility thresholds that are **not**
source requirements; they are project-level proposals that require approval and
freezing before test access.

---

## 2. Contradiction register

Each entry: ID, contradiction, evidence, status, resolution path. No entry is
resolved by this document; each requires an explicit decision/ADR.

| ID | Contradiction | Evidence | Status | Resolution path |
|---|---|---|---|---|
| C-01 | G5 contract omits entity association, multiview geometry, and known-reference-posterior KL, all of which are §24 capabilities. | `WAVE_03_G5_EVALUATION.md` §4 metric table vs v0.4 §24 | Open documentation gap | ADR: either add to G5 with supervision source, or record explicit deferral with justification |
| C-02 | Mask mean IoU 0.40 (G5 proposal) vs 0.80 cited as "source P2 target." | Closure proposal §2.4, §4.1, §9 D-03; archived v0.4 §24 has **no** mask IoU target; 0.80 appears only in the unregistered RHAN-Core 1.0 dossier (P2) and as IDF1 ≥ 0.80 in archived v0.4 (entity association, a different capability) | Open; the 0.80 is **not** a verified source requirement | ADR: (a) verify and accept the unregistered dossier as authority (would also require closing U-01 via provenance), or (b) set a project-level mask IoU target with justification, or (c) drop mask IoU from G5-v1. Do not treat 0.80 as normative until provenance is established |
| C-03 | G5 contract labels AP50 ≥ 0.70 a "SOURCE TARGET" but the source permits a preregistered baseline-relative gate when the label set differs. The CO3D development domain is single-object and constructed, so the label set differs from a real detection benchmark. | v0.4 §24 ("or a preregistered baseline-relative gate if the label set differs"); closure proposal D-02 | Open choice, must be frozen before evaluation | ADR: choose absolute AP50 ≥ 0.70 vs baseline-relative gate; freeze before test access |
| C-04 | Color family is in the ontology (`visual-ontology-v1`) and has a head, but is not a source requirement and has no labels anywhere. | `ontology.py`, closure proposal §3, §4.2 | Open scope question | ADR: keep color in ontology v1 as unsupported (reported uncalibrated), or move to a future ontology version (D-04) |
| C-05 | Real visibility is synthetic-only, but the G5 contract proposes visibility macro-F1 ≥ 0.50. | Closure proposal §3, §4.2; `WAVE_03_G5_EVALUATION.md` §4 | Open; synthetic-only evidence cannot be a real-data pass | ADR: keep synthetic-only and report as such, or fund annotation (D-05) |
| C-06 | Existence/detection-probability model is required by the ontology (cannot compile `entity_present` without it) but has no labels and no model. | `ontology.py`, closure proposal §3, §4.2 | Open | ADR: in or out of G5-v1 (D-06) |
| C-07 | The unregistered RHAN-Core 1.0 dossier's §24 differs materially from archived v0.4 (claims hierarchy C0–C5, P1–P5, E/W/A/G IDs, 95% paired bootstrap over sequences clustered by object id, Holm correction, ≥10,000 replicates). It is being cited informally (e.g., the 0.80 mask IoU) without provenance. | `WAVE_04_READINESS_ASSESSMENT.md` §1, §9 item 8; unregistered tree present in worktree | Open provenance gap; must not be used to close U-01 | Explicit provenance decision: either archive the dossier byte-for-byte and complete the clause comparison (closing U-01), or remove all citations to it from RHAN-ATLAS documents |
| C-08 | G5 contract uses "Stage 1B manifest 767 records" as the evaluation population, but the manifest is apple+bottle only and excludes banana; banana (378 frames) has no manifest, no hash record, and no approved split. | Closure proposal §3.4; `STAGE1B_ACQUISITION_MANIFEST.json` | Open (D-01) | Add a banana manifest with content hashes and a sequence-disjoint split, or exclude banana from G5-v1 |
| C-09 | The G5 contract's calibration protocol requires continuous (Gaussian NLL/coverage) calibration for box/mask/geometry, but the code only supports categorical artifacts (`UNCALIBRATED_CONTINUOUS`). | `rhan_atlas/perception/calibration.py`; closure proposal §5.2 | Open implementation prerequisite | Code change with its own verification before any box/mask/geometry claim |
| C-10 | No detection/box/mask metric implementation exists in the repository (no AP evaluator, no IoU code). | Closure proposal §6; repository audit | Open implementation gap | Implement and verify before any G5 metric claim |
| C-11 | Sample size: Forge 1 pp estimate (≈1,300) is REPORTED/UNVERIFIED; no pilot or power calculation exists. | Closure proposal §11; `WAVE_03_G5_EVALUATION.md` §7 | Open (D-09) | Wave 3 pilot + frozen power calculation |
| C-12 | Stage 1C test set is exposed and may be used only for descriptive postmortem; any confirmatory claim requires a newly constructed untouched test set. | `stage1c_final_verdict.md`; closure proposal §7 (exposure) | Open (see Section 4) | New sequence-disjoint holdout or accept exploratory-only status |
| C-13 | U-01 OPEN: Amendments 1.2/1.3 missing; no clause-level comparison complete for any priority topic. | `SPECIFICATION_COMPARISON.md`; `SUPERSESSION_MAP.md` | Open, must remain OPEN | Supply and archive Amendments 1.2/1.3 byte-for-byte, then complete clause comparison |

---

## 3. Path A feasibility (reassessed on actual available annotations)

Path A (G5 on currently permitted data) was proposed in the closure proposal as
"category head + constructed single-object detection head + synthetic visibility
+ categorical calibration." This section reassesses it against the actual
available annotations and answers the four required questions.

### 3.1 Available annotations (verified)

| Category | Local JPEGs | Manifest records | Annotation archives (box/mask/pose) | Mask PNGs | Sequence-level category |
|---|---|---|---|---|---|
| apple | 384 | 384 (train 240 / val 80 / test 64) | None locally | None | Yes (sequence) |
| bottle | 383 | 383 (train 240 / val 80 / test 63) | None locally | None | Yes (sequence) |
| banana | 378 | 0 (not in manifest) | `frame_annotations.jgz` (123,262 entries; 50 sequences) | None locally | Yes (sequence) |

Banana annotation coverage: 364/378 frames (96.3%) have a matching annotation
entry; 14 frames (3.7%) unmatched. All 364 matched frames carry mask path,
viewpoint (camera pose), depth, and meta fields. Permitted development banana
frames (if admitted): 320 (240 train + 80 val), of which 306 have annotations.

### 3.2 Q1 — How category labels become valid object-level targets without locally available masks

They **do not**, on the current evidence. The closure proposal's Section 3.1
justification is explicit and must be preserved: CO3D's sequence-level category
label can be treated as an object-level category label **only where** the single
annotated object in the frame is identified by a valid mask/box. The valid
annotation relationship is CO3D's object-centric capture model (one sequence
annotates one object; the mask PNG identifies that object's pixels). Where the
mask is absent, the sequence label cannot be assigned to any detection.

Consequences for Path A:
- On apple and bottle, there are **no masks locally**, so category supervision
  exists at the sequence level only and cannot be used as an object-level target
  without the mask link. Path A cannot train a category head on apple/bottle
  object-level targets today.
- On banana, masks are upstream (paths exist, pixels do not); 306/320 permitted
  development frames have annotation entries, so category supervision is
  available **only after mask acquisition**.
- Until acquisition, Path A's "category head on 3 classes" is not supportable as
  an object-level claim. It can only be trained on sequence-level labels without
  a mask link, which the proposal explicitly forbids as a silent conversion.

Therefore Path A's category component is **blocked by the same acquisition gap**
as the box/mask components, unless the project accepts sequence-level category
supervision without a mask link — which would require an ADR amending the
justification in closure proposal §3.1.

### 3.3 Q2 — How valid AP50 ground truth is constructed

AP50 ≥ 0.70 requires detection boxes + labels (target-present frames) and a
detection evaluator. On permitted data:

- CO3D has **no native detection label** and **no native bounding box**. Boxes
  are derived from mask PNGs (mask→bbox, threshold-based).
- No mask PNGs exist locally for any category. No box targets exist locally.
- Objectness/detection can only be constructed as a **single-object detection
  domain**: target-present frames vs. background crops, with the target
  identified by a mask. This is a constructed domain, not a real multi-object
  detection benchmark.

Conclusion: AP50 ground truth **cannot be constructed without mask acquisition**.
Path A's claim that it can train a detection head on "the constructed
single-object domain" assumes the construction inputs (masks) that are not
locally available. The construction rule itself is well-defined, but its inputs
are missing.

### 3.4 Q3 — Whether the detection evaluator can support that construction

No. There is **no detection evaluator and no AP metric code** in the repository
(closure proposal §6; repository audit). `rhan_atlas/perception/` implements the
heads (objectness, box mean, box log-variance, mask, category, color, visibility,
geometry) and the factor compiler, but no evaluation harness computes AP50, IoU,
or mask IoU. Implementing the evaluator is a prerequisite, not a formality, and
must be verified before any G5 metric claim.

### 3.5 Q4 — Whether the resulting evaluation measures a meaningful perceptual capability or merely a constructed single-object task

It measures a **constructed single-object task**, not real-world detection. This
must be labeled as such and cannot be extrapolated:
- Single-object scenes only; no multi-object, no clutter, no occlusion labels.
- Objectness is detection confidence, not existence; a missed detection is not
  `entity_present = 0`.
- The source explicitly permits a preregistered baseline-relative gate when the
  label set differs, which is the honest framing for this domain.

Therefore Path A, even if executed, yields a **bounded, constructed-domain
result**. It cannot support a claim of general detection capability. It can
support a claim of "constructed-domain detection on single-object CO3D frames"
with explicit limitations, provided the construction rule and negatives are
documented and the baseline-relative gate is preregistered.

### 3.6 Path A revised feasibility

| Path A component | Feasible today? | Blocker |
|---|---|---|
| Category head (object-level, 3 classes) | **No** | Mask link required; no masks locally for apple/bottle; banana masks upstream only |
| Constructed detection head (AP50) | **No** | Mask inputs missing; no detection evaluator; no metric code |
| Synthetic visibility (macro-F1) | Synthetic only | No real visibility labels; cannot be reported as real-data |
| Categorical calibration (ECE/Brier/NLL) | Partially | Code exists; no fitted artifact; no object-level labels without masks |
| Color head | No | No labels anywhere |
| Box/mask/geometry heads | No | No mask PNGs; no continuous calibration mechanism |
| Existence/detection-probability | No | No labels, no model |
| Association / multiview geometry | No | No identity labels; pose banana-only |

**Conclusion:** Path A is **not achievable as originally scoped** on the currently
permitted data, because every component that requires a mask link (category,
detection, box, mask) is blocked by the absence of locally available masks, and
the detection evaluator and metric code do not exist. Only the categorical
calibration *code* and the synthetic visibility *construction* are available;
neither constitutes a G5 result.

Path A can be redefined as a **narrower, honest scope**: G5-v1 on currently
permitted data would be limited to (a) a preregistered constructed-domain
detection evaluation **after** mask acquisition and evaluator implementation,
and (b) categorical calibration on sequence-level category labels **only if** the
project amends the §3.1 justification to permit sequence-level category
supervision without a mask link (an ADR). Absent that amendment, even the
category component is blocked.

---

## 4. Dataset and manifest reconciliation

### 4.1 The five distinct concepts

These must not be conflated. Each has a different status and authority.

| Concept | Definition | Current status | Authority |
|---|---|---|---|
| **Local file accounting** | Which files physically exist on disk (`data/co3d/`) | 1,145 JPEGs = 384 apple + 383 bottle + 378 banana; 1,145 total verified by `find` | Filesystem observation; no permission implied |
| **Manifest inclusion** | Which files are recorded in `STAGE1B_ACQUISITION_MANIFEST.json` with SHA-256 and split | 767 records (apple 384, bottle 383); train 480 / val 160 / test 127; all hashes match; 0 missing, 0 bad | `STAGE1B_ACQUISITION_MANIFEST.json`, SHA-256 `78d31aad…77b5f14` |
| **Data-use authorization** | Permission to use the data for a given purpose | CO3D v2 CC BY-NC 4.0; non-commercial; attribution; no redistribution. Institutional approval recorded for Stage 1B/1C development use. No authorization exists for banana (not in any manifest) or for any new acquisition | `STAGE1B_DATA_USE_REVIEW.md`; `DATA_USE_AND_APPROVAL_REQUIREMENTS.md` |
| **Split assignment** | Train/validation/test partition | Manifest: 60 train / 20 val / 20 test sequences (apple+bottle). Banana: 30 train / 10 val / 10 test sequences per CO3D's few-view lists (unverified locally against a frozen split) | Manifest (verified, 0 overlap) for apple/bottle; banana split unverified |
| **Annotation availability** | Whether box/mask/pose labels exist for the frames | apple/bottle: none locally. banana: annotation archives exist (mask paths, pose, depth), but no mask PNGs locally | Local filesystem audit |

### 4.2 Does adding a manifest grant permission? No.

A manifest is a **record**, not a **permission**. Adding a banana manifest would
record content hashes and a split; it would not by itself grant data-use
authorization, which requires supervisor/institutional approval, non-commercial
confirmation, approved storage, approved subset and size, no-redistribution
confirmation, and compute/storage budget approval (see
`DATA_USE_AND_APPROVAL_REQUIREMENTS.md`). The Stage 1 gate recorded
"model training: not authorized" as a blocker; head training requires an explicit
authorization record even on permitted data. Therefore:

- Banana cannot enter the G5 population on the basis of a manifest alone.
- Banana can enter only if (a) a banana manifest with content hashes and a
  sequence-disjoint split is added, **and** (b) data-use authorization for banana
  development sequences is explicitly recorded, **and** (c) the Stage 1 training
  authorization gate is superseded by a recorded approval.
- Even then, banana's test sequences (10 sequences, 58 frames) are part of the
  exposed Stage 1B test partition and cannot support confirmatory evaluation
  (Section 5).

### 4.3 Can banana legitimately enter the G5 population?

**Conditionally, and only as development data.** Banana is the only category with
local annotation archives, which makes it the only candidate for box/mask/pose
supervision on the current data. But:
- Banana is CC BY-NC 4.0 (same as apple/bottle); non-commercial constraints apply.
- Banana has no manifest and no content-hash record; sequence-disjoint split
  discipline is unverified locally.
- Banana's annotation archives contain mask/pose/depth *paths* but no mask PNGs;
  acquisition of the PNGs is required.
- Banana test sequences are exposed (Section 5).
- Only 320 development frames (240 train + 80 val) are permitted; 306 have
  annotations; 14 do not.

So banana can enter the G5 **development** population (train + validation) under
an explicit authorization and manifest, but not the confirmatory test population
without a new untouched holdout.

---

## 5. Evaluation exposure audit

### 5.1 Historical exposure status of the proposed held-out sequences

The "held-out test split" referenced throughout the G5 contract
(apple 64 + bottle 63 + banana 58 frames; 30 sequences) is **not untouched**.
It has been exposed by prior evaluation:

| Prior study | Test partition used | Outcome | Status of test set |
|---|---|---|---|
| Stage 1B | 30 sequences (20 apple/bottle + 10 banana), 185 frames | Baseline comparison; 100% test accuracy reported for baselines | **Exposed** — used for evaluation and reporting |
| Stage 1C | Same Stage 1B test partition | Final evaluation; RHAN advantage not supported (−1.67 pp, 95% CI [−4.33, +0.67], p=0.194) | **Exposed** — final test evaluation completed |

The Stage 1C final verdict is explicit: *"The Stage 1C test set may be used only
for descriptive postmortem analysis. Any Stage 1D confirmatory claim must use a
newly constructed untouched test set."* This applies equally to G5: reusing the
same test sequences for a G5 confirmatory claim would be a confirmatory claim on
an exposed test set, which the source verification discipline (§24 "Verification
discipline") and the Stage 1C verdict both prohibit.

### 5.2 Can the existing Stage 1C test partition support exploratory evaluation?

**Yes, for exploratory/descriptive analysis only.** It may be used for
postmortem, diagnostic, and constructed-domain exploration, provided results are
labeled exploratory and not confirmatory. It may not be used to freeze
thresholds, select models, or claim a pass.

### 5.3 Can it support confirmatory evaluation?

**No.** Confirmatory evaluation requires an untouched, sequence-disjoint
population that has not been used for model selection, threshold tuning, or
prior reporting. The Stage 1B/1C test partition fails this criterion.

### 5.4 Smallest valid source of a genuinely untouched sequence-disjoint evaluation population

Options, in order of increasing cost and scope:

1. **Unused banana sequences.** Banana has 50 local sequences; Stage 1B used 30
   (10 per split). The remaining 20 sequences (≈120–160 frames) are unused and
   unexposed. However, they are not manifest-governed, not hash-recorded, and
   not authorization-covered. They would require a banana manifest and
   authorization before use. Even then, 20 sequences is a small holdout and
   may be underpowered for per-category claims.
2. **Unused upstream CO3D sequences.** CO3D v2 has 816 apple train / 50 val /
   50 test sequences available upstream (per `stage1c_split_manifest.json`),
   of which Stage 1B used 30 apple + 30 bottle + 30 banana. Thousands of
   sequences remain unacquired. A bounded acquisition of development + holdout
   sequences for apple and bottle (with annotations) would provide a fresh
   holdout, but requires ADR, authorization, storage, and annotation acquisition.
3. **uCO3D.** CC BY 4.0, ~170,000 videos, ~1,070 categories, segmentation
   yes. Preserves the object-centric, sequence-level, mask-supervised character.
   Requires an ADR (new dataset, new ontology version, new manifest, new class
   vocabulary) and authorization. The only candidate that preserves the
   contract's unit of analysis while improving diversity and licensing.

**Recommendation:** If confirmatory G5 evaluation is required, the project must
either (a) construct a new holdout from unused banana sequences (smallest,
cheapest, but small and unverified), or (b) acquire a bounded upstream subset
with a fresh holdout split (moderate cost), or (c) adopt uCO3D under an ADR
(largest scope, best diversity). In all cases, the new holdout must be
sequence-disjoint from all Stage 1B/1C sequences and must not be opened until
artifacts are frozen.

---

## 6. Comparison of closure strategies

All four strategies preserve all 16 ambitions. Each is evaluated on what it
delivers, what it leaves unsupported, and its cost/authorization burden.

### Strategy 1 — G5 restricted to the existing CO3D development scope (Path A, narrowed)

- **Scope:** Constructed-domain detection + categorical calibration on the
  currently permitted development data, after mask acquisition and evaluator
  implementation. Color, real visibility, existence, association, multiview
  geometry reported as unsupported.
- **Delivers:** A bounded, constructed-domain G5 result (AP50 on single-object
  frames, category top-1, ECE/Brier/NLL) with honest labeling.
- **Leaves unsupported:** Box, mask, color, real visibility, existence,
  association, multiview geometry, and any general detection claim.
- **Cost/authorization:** Requires mask acquisition (apple/bottle archives do
  not exist locally; banana archives exist but PNGs do not), training
  authorization, evaluator implementation, and continuous calibration code. The
  mask link justification (closure proposal §3.1) must be amended or masks
  acquired before category supervision is valid.
- **Verdict:** Feasible only after acquisition and code work; not achievable
  today. Delivers the smallest honest G5 result.

### Strategy 2 — G5 after approved CO3D annotation acquisition (Path B)

- **Scope:** Strategy 1 plus box and mask heads, by acquiring the annotation
  archives and mask PNGs that already exist upstream, for development sequences
  only.
- **Delivers:** Box median IoU, mask mean IoU, geometry uncertainty calibration,
  in addition to Strategy 1's metrics.
- **Leaves unsupported:** Color, real visibility, existence, association,
  multiview geometry (banana pose only, and only if banana is admitted).
- **Cost/authorization:** Supervisor/institutional approval for a bounded,
  category-limited acquisition (apple, bottle, banana development sequences only;
  no test sequences; no new categories). Storage (archives 66–117 GB compressed).
  Filename/annotation join verification (14/378 banana frames unmatched).
  Derived-box declaration (box is derived from masks, not a native label).
  Continuous calibration code addition.
- **Verdict:** Delivers the most within-CO3D evidence. Requires the most
  authorization and storage. The 0.40 vs 0.80 mask IoU question (C-02) must be
  resolved before any mask threshold is frozen.

### Strategy 3 — A separately approved additional dataset

- **Scope:** Adopt uCO3D (or, with normative amendment, COCO/Argoverse 2) as
  the primary or supplementary dataset.
- **Delivers:** uCO3D improves instance diversity (1,070 categories), licensing
  (CC BY 4.0), and preserves the object-centric sequence-level mask-supervised
  character. It is the only candidate that does not require changing the unit of
  analysis.
- **Leaves unsupported:** Nothing additional beyond what CO3D leaves unsupported;
  color/visibility/existence/association still require labels.
- **Cost/authorization:** ADR (new dataset, new ontology version, new manifest,
  new class vocabulary). Authorization for acquisition. Non-commercial
  confirmation (uCO3D is CC BY 4.0, more permissive but attribution required).
- **Verdict:** Best long-term candidate for diversity and licensing, but does not
  by itself resolve the unsupported capabilities (color, visibility, existence,
  association). COCO and Argoverse 2 would require normative amendments to the
  evaluation unit or domain and are not recommended for G5-v1.

### Strategy 4 — A normative amendment reallocating requirements to later gates

- **Scope:** Amend the G5 contract so that color, real visibility, existence,
  association, multiview geometry, and the mask IoU value are explicitly either
  (a) removed from G5-v1 with documented justification (deferred to a later
  ontology version), or (b) given a specified supervision source, annotation
  protocol, and evaluation population.
- **Delivers:** A coherent, non-contradictory G5 scope. Removes the 0.40 vs 0.80
  ambiguity by either ratifying a value or dropping mask IoU from G5-v1.
  Reallocates entity association, multiview geometry, and known-reference
  posterior KL to their correct gates (G4, G6/G7/G8).
- **Leaves unsupported:** Whatever is deferred remains unsupported until its
  later gate.
- **Cost/authorization:** ADR + amendment; requires project-owner/supervisor
  approval. Does not require data acquisition.
- **Verdict:** The only strategy that resolves the *normative* contradictions
  (C-01, C-02, C-04, C-05, C-06) without changing any threshold or fabricating
  evidence. Recommended as the first step, before any data acquisition or
  training.

### 6.1 Recommended combination

**Strategy 4 first (normative amendment), then Strategy 2 (acquisition) if
approved, with Strategy 3 (uCO3D) held as a future option.** Concretely:

1. Freeze the G5-v1 scope by ADR: G5 covers visual localization (AP50 or
   baseline-relative gate) and reliability/calibration (ECE/Brier) only.
   Reallocate entity association, multiview geometry, and known-reference-
   posterior KL to G4/G6/G7/G8. Resolve color, visibility, existence as
   deferred or in-scope-with-annotation.
2. Resolve the mask IoU question by ADR: either ratify a value (with provenance
   for 0.80 if the unregistered dossier is accepted) or drop mask IoU from
   G5-v1. Do not leave 0.40 and 0.80 both in circulation.
3. If acquisition is approved (Path B): acquire mask PNGs + annotation archives
   for development sequences only; implement the detection evaluator and
   continuous calibration; train box/mask/category/detection heads; fit
   calibration on validation; freeze artifacts; run one held-out evaluation on a
   genuinely untouched holdout.

---

## 7. Test-exposure assessment (summary)

- The proposed G5 held-out split (30 sequences) is **exposed** by Stage 1B and
  Stage 1C evaluation. It supports **exploratory** evaluation only.
- It does **not** support **confirmatory** evaluation. Confirmatory claims
  require a newly constructed, sequence-disjoint, untouched population.
- Smallest valid fresh holdout sources: unused banana sequences (≈20
  sequences, small, unverified), unused upstream CO3D sequences (moderate
  acquisition), or uCO3D (largest scope, best diversity).
- No previously exposed observation may be described as a fresh independent
  holdout.

---

## 8. Revised closure-path feasibility (summary table)

| Path | Feasible today? | Blocker | Delivers |
|---|---|---|---|
| A (permitted data) | **No** (as originally scoped) | No masks locally; no detection evaluator; no metric code; category supervision blocked without mask link | Constructed-domain detection + calibration only, after acquisition + code |
| B (after acquisition) | **No** (pending approval) | Acquisition approval; storage; derived-box declaration; continuous calibration code | Box + mask + geometry uncertainty, in addition to A |
| C (normative amendment) | **Yes** (documentation only) | ADR + approval | Coherent G5 scope; resolves contradictions without training or data |

---

## 9. Recommended decision

1. **Do not run G5 now.** No trained heads, no calibration artifacts, no frozen
   thresholds, no untouched holdout, no detection evaluator, no metric code.
   G5 remains `NOT RUN`.
2. **Adopt Strategy 4 (normative amendment) as the immediate next step.** It is
   the only action that resolves the normative contradictions (entity
   association, multiview geometry, known-reference-posterior KL placement; mask
   IoU 0.40 vs 0.80; color/visibility/existence scope) without fabricating
   evidence or changing thresholds silently. It requires an ADR and
   project-owner/supervisor approval.
3. **Do not begin Path A or Path B work** (training, acquisition) until the ADR
   is approved and the G5-v1 scope is frozen, because the current scope is
   internally contradictory and any result would be uninterpretable.
4. **Do not describe the Stage 1B/1C test partition as a fresh holdout.** If
   confirmatory evaluation is required, construct a new untouched population
   (Section 5.4).
5. **Do not cite the unregistered RHAN-Core 1.0 dossier as authority.** Either
   verify and archive it (closing U-01) or remove all citations to it, including
   the 0.80 mask IoU reference.
6. **Preserve U-01 OPEN** until Amendments 1.2/1.3 are supplied and archived and
   the clause-level comparison is complete.
7. **Do not start Wave 4.** Wave 4 remains blocked on G3 PASS, G4 PASS, and
   G5 PASS.

---

## 10. Ambition-retention register (all 16 retained)

No ambition is dropped, reduced, or marked complete by this document.

| # | Ambition | Status | G5 relevance |
|---|---|---|---|
| 1 | Probabilistic temporal perception (FL-RBPF) | Implemented; C1-C partial | G4 still FAIL; unaffected |
| 2 | Independent exact verification | Complete for T≤2 | Unchanged |
| 3 | Assignment enumeration with tail certificates | Complete | Unchanged |
| 4 | Murty/branch-and-bound disjoint dispatch | Complete | Unchanged |
| 5 | Continuous 8-D UKF state | Complete (C1-A) | Unchanged |
| 6 | Fixed-lag smoothing | Implemented; unverified vs exact smoother | Unchanged |
| 7 | Boundary checkpointing | Partial (RNG resume fixed in C1-C) | Unchanged |
| 8 | Visual encoder identity (DINOv2 ViT-B/14) | Complete (identity verified) | Frozen; unchanged |
| 9 | Detection/box/mask/color/visibility heads | Not started | This document specifies supervision and training path |
| 10 | Factor calibration (ECE ≤ 0.05) | Not started | Calibration protocol specified |
| 11 | G5 held-out evaluation | NOT RUN | This document defines what evidence would allow PASS |
| 12 | Evidence integration | Complete (Wave 1) | Unchanged |
| 13 | Audit/serialization/config immutability | Complete | Unchanged |
| 14 | Runtime config & budgets | Complete | Unchanged |
| 15 | Synthetic acceptance (G6-S) | Proposed (C3) | Unchanged; not started |
| 16 | Real-data acceptance (G6-R) | Blocked on G5 | Unchanged; still blocked |

---

## 11. Decisions requiring project-owner or supervisor approval

| ID | Decision | Why approval is required |
|---|---|---|
| D-01 | Does G5-v1 include banana (requires banana manifest + authorization)? | Banana has no manifest, hash record, or authorization; admission is a data-use decision |
| D-02 | Detection gate: absolute AP50 ≥ 0.70 vs preregistered baseline-relative gate? | Source permits either; choice must be frozen before evaluation |
| D-03 | Mask mean IoU: ratify 0.40, ratify 0.80 (with provenance), or drop from G5-v1? | Normative gap; 0.80 is not a verified source requirement (unregistered dossier) |
| D-04 | Color family: keep in ontology v1 as unsupported, or move to future ontology version? | No labels exist; source does not require color |
| D-05 | Real visibility: keep synthetic-only, or fund annotation? | No 4-class ground truth exists |
| D-06 | Existence/detection-probability model: in or out of G5-v1? | Ontology prohibits compiling `entity_present` without it; no labels |
| D-07 | Entity association IDF1 ≥ 0.80: evaluate on CO3D (impossible) or defer to a later gate? | No instance IDs or multi-object tracks |
| D-08 | Multiview geometry: include banana-only gate, or defer? | Pose available for 378 frames only |
| D-09 | Sample-size plan: adopt or replace the Forge 1 pp estimate (REPORTED/UNVERIFIED)? | Requires pilot + frozen power calculation |
| D-10 | Head-training authorization: is the Stage 1 "model training not authorized" gate superseded? | Must be recorded before training begins |
| D-11 | uCO3D as a future primary dataset: ADR needed before any acquisition | Licensing and ontology impact |
| D-12 | COCO/Argoverse 2: confirm out of scope for G5-v1 (they change evaluation unit/domain) | Requires explicit decision |
| D-13 (new) | Provenance of the unregistered RHAN-Core 1.0 dossier: archive byte-for-byte and close U-01, or remove all citations? | Required before the 0.80 target or any P-level criterion can be treated as authoritative |
| D-14 (new) | Confirmatory holdout: construct from unused banana sequences, acquire upstream CO3D subset, or adopt uCO3D? | Required before any confirmatory G5 claim |
| D-15 (new) | Amend the §3.1 mask-link justification to permit sequence-level category supervision without a mask link, or require mask acquisition first? | Determines whether category supervision is available on current data |

---

## 12. Sources consulted

- `RHAN-ATLAS/14_VALIDATION/WAVE_03_G5_CLOSURE_PROPOSAL.md` (C2 closure proposal)
- `RHAN-ATLAS/14_VALIDATION/WAVE_03_G5_EVALUATION.md` (`g5-eval-v1`)
- `RHAN-ATLAS/14_VALIDATION/WAVE_02_C2_G5_FEASIBILITY_AUDIT.md`
- `RHAN-ATLAS/14_VALIDATION/ACCEPTANCE_MATRIX.md`
- `RHAN-ATLAS/14_VALIDATION/WAVE_03_TRACEABILITY.md`
- `RHAN-ATLAS/14_VALIDATION/WAVE_04_READINESS_ASSESSMENT.md`
- `RHAN-ATLAS/00_PROJECT_CHARTER/SOURCE_AUTHORITY/README.md`, `SUPERSESSION_MAP.md`, `SPECIFICATION_COMPARISON.md`, `MISSING_SOURCE_NOTICE.md`
- `RHAN-ATLAS/00_PROJECT_CHARTER/SOURCE_AUTHORITY/verbatim/RHAN_FULL_VISION_ARCHITECTURE_v0.4_source.txt` (§24)
- `RHAN-ATLAS/00_PROJECT_CHARTER/SOURCE_AUTHORITY/verbatim/AMENDMENT_1_1_SOLVER_REFINEMENT.md`
- `RHAN-ATLAS/rhan-system-architecture-specification/RHAN_FULL_VISION_ARCHITECTURE/24_VALIDATION_AND_ACCEPTANCE_CRITERIA.md` (unregistered; cited for provenance comparison only)
- `research/stage1b_evidence_integration_v1/STAGE1B_ACQUISITION_MANIFEST.json` (767 records, hash verified)
- `research/stage1b_evidence_integration_v1/STAGE1B_*` (data use, split audit, limitations, sample accounting)
- `research/stage1_dataset_gate_v2/DATA_USE_AND_APPROVAL_REQUIREMENTS.md`, `STAGE1_DATASET_GATE_VERDICT.md`
- `research/stage1c_scientific_closeout_v1/stage1c_final_verdict.md`
- `data/co3d/banana_extracted/banana/{frame_annotations.jgz, sequence_annotations.jgz, set_lists, eval_batches}` (local audit)
- `rhan_atlas/perception/{ontology,heads,calibration,factor_compiler}.py`

---

## 13. Verification performed for this document

- No model was trained; no calibration artifact was fitted; no test partition was
  opened; no threshold was changed; no Wave 4 work was started.
- No acceptance-matrix modification was made; G5 remains `NOT RUN`.
- No commit was made.
- Manifest integrity: 237 entries, verified (`sha256sum -c` OK, 2026-11-27).
- All 16 ambitions retained (Section 10).
- U-01 remains OPEN.
