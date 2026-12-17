# Wave 3 G5 Closure Proposal

**Status:** PROPOSAL — **G5 still NOT RUN** · **Contract:** `g5-eval-v1` ·
**Threshold proposal:** `g5-threshold-proposal-v1` · **Date:** 2026-11-27
**Scope:** Investigation and specification only. No G5 thresholds were changed, no
model was trained, no calibration artifact was fitted, no excluded partition was
opened, and no Wave 4 work was started. G5 remains `NOT RUN`.

This document is the output of the C2 closure investigation requested after the
C1-C / G4 forensic work. It determines exactly what evidence would legitimately
allow G5 to pass, and records the blockers that remain. It does not mark G5
passed, does not freeze any threshold, and does not amend the G5 contract. All
16 architectural ambitions remain in scope (Section 12).

---

## 1. Executive summary

1. **G5 cannot run today.** There are no trained heads, no validation-fitted
   calibration artifacts, no frozen numerical thresholds, and no held-out
   evaluation. The Wave 3 subsystem is a measurement subsystem with synthetic
   contract tests only.
2. **The permitted development data can support a subset of G5, not the whole
   contract.** Of the 1,145 local JPEGs, the manifest governs 767 (apple +
   bottle, train 480 / validation 160 / test 127). The remaining 378 are banana
   frames (30 train / 10 validation / 10 test sequences) that are not in the
   manifest. Of those, only the banana category carries per-frame annotation
   archives locally; apple and bottle carry **no** box or mask annotations
   locally. Camera pose exists for banana only.
3. **The 1,145 vs 767 JPEG discrepancy is resolved, not a data defect:** it is
   the banana subset (378 frames), which has no manifest and no content-hash
   record. This must be recorded explicitly before any G5 run.
4. **Supervision availability, in one line:** category labels are available for
   all three categories; box and mask supervision is upstream (CO3D masks) but
   not locally available for apple/bottle and only partially matched for banana;
   color has no labels anywhere; visibility is synthetic-only; geometry variance
   has no residuals without boxes; objectness/existence has no calibrated model.
5. **The source-authority targets (v0.4 §24) are narrower and harder than the
   G5 proposal.** The source requires AP50 ≥ 0.70 (or a preregistered
   baseline-relative gate if the label set differs), ECE ≤ 0.05 with Brier better
   than prior-only, entity-association IDF1 ≥ 0.80, multiview geometry median
   reprojection error ≤ 2% of image diagonal, and known-reference-posterior mean
   KL ≤ 0.05 nats. The G5 proposal's mask IoU 0.40 is *below* the source P2
   target of 0.80. Color is not a source requirement at all.
6. **Three closure paths are proposed** (Section 8): A — G5 on currently
   permitted data (category + constructed detection domain + synthetic
   visibility; box/mask/color remain out of scope unless acquired); B — G5 after
   an explicitly approved CO3D annotation/mask acquisition (no new dataset); C —
   G5 not achievable under the existing contract without a normative amendment
   (color, real visibility, existence, association, multiview geometry, and the
   0.40-vs-0.80 mask gap).
7. **No threshold is changed by this proposal.** Where a proposed threshold is
   statistically or operationally infeasible, that is reported as a limitation and
   a separately reviewable decision is proposed, not a modification.

---

## 2. Existing contract audit (`WAVE_03_G5_EVALUATION.md`, `g5-eval-v1`)

### 2.1 Frozen items (must not change without an amendment)

| Item | Frozen value / rule |
|---|---|
| Backbone identity | DINOv2 ViT-B/14, LVD-142M, no registers; checkpoint SHA-256 `0b8b82f8…8c73` |
| Preprocessing | `preprocess-v1-518-rgb-imagenet` (518×518, RGB, ImageNet mean/std, no EXIF transpose) |
| Encoder version | `wave3-visual-encoder-v1` |
| Ontology | `visual-ontology-v1` (closed proposition set; extension needs new version + supervision) |
| FPN | 1×1 lateral + 3×3 smoothing, strides 14/28/56 |
| Query decoder | 64 queries, 256-D, deformable multi-level attention |
| Object / scene representation | 256-D (scene is context only) |
| Sampling unit | sequence, not frame |
| Calibration-fit rule | fit heads on train; fit calibration on validation only; freeze artifact + hash; evaluate test once |
| Baseline list | prior-only categorical; random/untrained; full model; FPN ablations; decoder/query ablations; factor ablations; calibrated vs uncalibrated; detection-only |
| Uncertainty method | 95% percentile bootstrap, 1,000 sequence-level resamples; paired bootstrap for differences |
| Test-exclusion rule | no test access until artifacts frozen; no threshold tuning on test |
| Source targets | AP50 ≥ 0.70; ECE ≤ 0.05; Brier better than prior-only |

### 2.2 Proposed / not frozen items (unchanged by this proposal)

| Item | Status |
|---|---|
| Box median IoU 0.50 | PROPOSED — NOT FROZEN |
| Mask mean IoU 0.40 | PROPOSED — NOT FROZEN |
| Category top-1 accuracy 0.60 | PROPOSED — NOT FROZEN |
| Visibility macro-F1 0.50 | PROPOSED — NOT FROZEN; synthetic-only evidence |
| Color top-1 accuracy | UNRESOLVED — no valid labels |
| Factor NLL | no numerical threshold |
| Worst-class ECE | report; no frozen threshold |
| Reliability curve | informational |
| Dataset manifest completeness | NOT FROZEN (767 vs 1,145 open) |
| Box/mask/color supervision | NOT FROZEN |
| Sample size | NOT FROZEN (Forge 1 pp estimate REPORTED/UNVERIFIED) |
| Trained checkpoints | NOT FROZEN |
| Calibration artifacts | NOT FROZEN |

### 2.3 Missing requirements (not present in the contract but required by the source or by the architecture)

- **Entity association (IDF1 ≥ 0.80)** — source v0.4 §24 lists it as a visual
  capability gate; the G5 contract does not mention association at all, even
  though `same_entity` is a compilable proposition and the ontology exposes it.
- **Multiview geometry (median reprojection error ≤ 2% of image diagonal)** —
  source target; contract omits it.
- **Known-reference-posterior mean KL ≤ 0.05 nats** — source target; contract
  omits it (relevant to G4/G5 overlap).
- **Existence / detection-probability model** — the ontology explicitly
  prohibits compiling `entity_present` without a calibrated detection-probability,
  visibility, and existence model. The contract mentions objectness but no
  existence gate.
- **Color family** — not a source requirement; introduced by the blueprint
  ontology. Its supervision status is "no valid labels anywhere."
- **Camera identity / session grouping** — unavailable (`camera_name` null); no
  provenance claim permitted.
- **Power calculation / sample-size plan** — required before freezing; not done.

### 2.4 Conflict to record (not resolved here)

The G5 proposal sets mask mean IoU 0.40 while the source authority (v0.4 §24,
P2) sets mask IoU ≥ 0.80. The contract's 0.40 is a *proposal*, not a frozen
threshold, so it has not been violated — but the gap must be reconciled by an
explicit decision before any test access. This proposal does **not** reconcile
it; it records it as an unresolved decision (Section 9, D-03).

---

## 3. Supervision availability matrix

For every perception output required by the actual G5 contract and the ontology,
the actual availability and provenance of valid supervision.

| Target | Source dataset | Annotation type | Granularity | Train/Val/Test partitions | Quality / known limitations | Valid for intended prediction? |
|---|---|---|---|---|---|---|
| Objectness (detection confidence) | CO3D v2 (object-centric sequences) | Constructed from masks + background crops; CO3D has no explicit detection label | Per-frame, single target object | Stage 1B split: 90 train / 30 val / 30 test sequences (1,145 frames) | Single-object scenes only; no multi-object negatives; no clutter labels; CO3D test frames excluded from confirmatory use | **Partially** — constructed domain only; a preregistered baseline-relative gate is permitted by the source when the label set differs |
| Bounding-box localization (c_x,c_y,w,h) | CO3D v2 foreground masks (upstream) | **Derived** from mask PNGs (mask→bbox, threshold-based) — CO3D has no bbox field | Per-frame, one box per target object | Available only where mask PNGs are acquired; none local for apple/bottle | Filename/annotation frame-number mismatch (18.4% historical; 14/378 banana frames unmatched in this audit); box is a derived annotation, not a native label | **Yes where masks are acquired**, subject to declaring the derivation and threshold |
| Soft mask | CO3D v2 foreground masks (upstream) | Native mask PNG (binary foreground) per frame | Per-frame, single object | Same as above | Masks are single-object, no instance separation; occlusion not labeled | **Yes where masks are acquired** |
| Category | CO3D v2 sequence category label | Sequence-level category (apple/banana/bottle) | Sequence-level, inherited by the single target object | All 1,145 frames (manifest 767 + banana 378) | Only 3 categories; labels shared across splits; no unseen-category evaluation within G5 | **Yes, conditionally** — valid object-level only through the mask/box link; see 3.1 |
| Color family | None | None | — | None | No valid color labels anywhere in CO3D development records | **Unsupported / uncalibrated** |
| Visibility (visible/partial/occluded/outside FOV) | Controlled occlusion construction only | Synthetic construction | Per-frame, constructed | Synthetic only | No real visibility labels; depth maps could support a derived occlusion ratio but no 4-class ground truth | **Synthetic only** |
| Geometry uncertainty (log variances) | Held-out box residuals | Derived from box targets | Per-detection | Requires box targets first | None without box targets | **Not available without box targets** |
| Object token / scene token | No direct label | Representation only | — | — | Not supervised heads | Not a supervised head |
| Existence / detection probability | None | None | — | None | No calibrated p_D, visibility, or existence model | **Not implemented** (ontology prohibits compiling `entity_present`) |
| Association (`same_entity`) | None in CO3D | Requires identity-labeled sequences | Sequence/pair | None (single object per sequence) | CO3D exposes no instance ID; no multi-object tracks | **Unsupported on CO3D**; source target IDF1 ≥ 0.80 cannot be evaluated |
| Multiview geometry (reprojection error) | CO3D viewpoint (pose) | Camera pose per frame | Per-frame | Banana only (378 frames); apple/bottle have no pose locally | Pose available for 378/1,145 frames (banana only) | **Partially** — banana only, and requires the 2% gate to be preregistered |

### 3.1 Critical justification: sequence-level category → object-level supervision

The contract and this proposal treat CO3D's sequence category as an object-level
category label **only where** the single annotated object in the frame is
identified by a valid mask/box. The valid annotation relationship is CO3D's
object-centric capture model: one sequence annotates one object, and the mask PNG
identifies that object's pixels in each frame. Where the mask is absent, the
sequence label cannot be assigned to any detection and the frame is unusable for
the category head. This is an explicit, recorded justification; it is not a
silent conversion. Consequences:

- Category supervision is available for the 306 matched banana frames (of 320
  permitted development frames) **after** mask acquisition, and for apple/bottle
  only after their annotation archives and masks are acquired.
- Until acquisition, category supervision exists at the sequence level only and
  cannot be used as an object-level target without the mask link.

### 3.2 Banana annotation coverage (local audit)

- 50 local banana sequences, 378 frames.
- 364/378 frames (96.3%) have a matching entry in the local
  `frame_annotations.jgz`; 14 frames (3.7%) have no matching annotation
  (consistent with the historical 18.4% filename/annotation mismatch, though the
  local subset is better).
- All 364 matched frames carry a mask path, a viewpoint, depth, and
  `meta.frame_type` / `frame_splits`.
- 10 of the 50 sequences are the Stage 1B test partition (excluded): 58 frames.
- Permitted development banana frames: 320 (240 train + 80 validation), of which
  306 have annotations.
- No mask PNGs are present locally; only annotation archives.

### 3.3 Manifest integrity (apple + bottle)

- 767 records: train 480 (60 sequences), validation 160 (20), test 127 (20).
- All 767 local paths exist and SHA-256 hashes match (0 missing, 0 bad).
- Sequence overlap train/validation, train/test, validation/test: 0.
- Every train/validation sequence has exactly 8 frames; test sequences have 3–10.
- 6 duplicate-content frames exist, all within the test partition (one is
  cross-category: an apple frame identical to a bottle frame). No train/val
  leakage from exact duplicates.
- No annotation archives, masks, depth, or pose for apple/bottle are present
  locally.

### 3.4 The 1,145 vs 767 discrepancy (resolved)

`data/co3d` contains 1,145 JPEGs: 384 apple + 383 bottle (manifest-governed)
+ 378 banana (not in the manifest). The manifest is apple+bottle only. The
difference is therefore the banana subset, which has no manifest, no content-hash
record, and no approved split record in `STAGE1B_ACQUISITION_MANIFEST.json`.
This must be reconciled (either a banana manifest is added with the same
sequence-disjoint discipline, or banana is excluded from G5) before any G5 run.

---

## 4. Dataset feasibility

### 4.1 Can the permitted CO3D development data satisfy the unchanged G5 contract?

**Partially.** Concretely:

| Requirement | Satisfiable on permitted data? | Detail |
|---|---|---|
| Detection AP50 ≥ 0.70 | **Conditionally** | Only as a constructed single-object detection domain (target present vs. background crops). The source explicitly permits a preregistered baseline-relative gate when the label set differs. No multi-object, no clutter labels. |
| Box median IoU 0.50 (proposed) | **No, without acquisition** | No box targets locally for apple/bottle; banana has annotation paths but no mask PNGs. |
| Mask mean IoU 0.40 (proposed) | **No, without acquisition** | Same as above. |
| Category top-1 0.60 (proposed) | **Yes, conditionally** | 3 categories, sequence-level labels; valid object-level only after mask link (Section 3.1). Test sequences excluded. |
| Color top-1 | **No** | No labels anywhere. |
| Visibility macro-F1 0.50 (proposed) | **Synthetic only** | No real visibility labels; construction protocol exists. |
| Factor ECE ≤ 0.05 | **Yes, if heads are trained and calibrated** | Requires validation-fitted artifacts; none exist. |
| Factor Brier better than prior-only | **Yes, if heads are trained and calibrated** | Same. |
| Factor NLL | **Yes, if heads are trained and calibrated** | No numerical threshold to meet. |
| Association IDF1 ≥ 0.80 (source) | **No** | CO3D has no instance IDs or multi-object tracks. |
| Multiview geometry reprojection ≤ 2% (source) | **Partially** | Banana pose only (378 frames); requires preregistration. |
| Known-reference-posterior KL ≤ 0.05 nats (source) | **Not a G5 data question** | Covered by G4 synthetic evaluation; not a real-data perception metric. |

### 4.2 What remains unsupported on permitted data

1. Box and mask supervision for apple and bottle (no annotation archives locally).
2. Mask PNGs for all categories (annotation paths exist, pixels do not).
3. Color-family labels (no source anywhere).
4. Real visibility labels (synthetic construction only).
5. Geometry variance calibration (no box residuals).
6. Existence / detection-probability model (no labels, no model).
7. Association labels (no multi-object sequences).
8. Camera identity / session grouping (`camera_name` null).
9. A banana manifest and content-hash record.

### 4.3 Additional datasets (evaluated separately; none is automatically permitted)

**uCO3D** (CC BY 4.0, ~170,000 videos, ~1,070 categories, segmentation yes):
- Annotation compatibility: high — same CO3D schema family (frame/sequence annotations, masks, poses); minimal ontology change.
- Class compatibility: much broader category set; would require a new ontology version and a new class vocabulary, or a subset mapped onto the 3 G5 categories.
- Domain: object-centric multi-view, same capture style as CO3D; better instance diversity.
- Licensing: CC BY 4.0 — more permissive than CO3D (CC BY-NC 4.0) and uCO3D allows commercial use; attribution still required.
- Sequence-level split integrity: official SQLite subset lists; can be enforced sequence-disjoint.
- Requires ADR/amendment: yes (new dataset, new ontology version, new manifest).
- Changes the G5 contract: yes (dataset identity, class vocabulary, manifest hash).

**COCO** (annotations CC BY 4.0; images Flickr-licensed):
- Annotation compatibility: boxes and instance masks and 80 categories exist, but no sequence structure, no temporal frames, no camera pose.
- Class compatibility: 80 categories; overlap with CO3D's 3 is small.
- Domain: web images, not object-centric video; single views; no temporal association.
- Licensing: annotations CC BY 4.0; images under Flickr terms — redistribution and derived-image constraints apply; institutional review required.
- Sequence-level split integrity: **not applicable** — COCO has no sequences. Using it would require amending the G5 contract's unit of analysis from sequence to image, which contradicts the frozen sequence-level rule. This is a normative change, not a data addition.
- Requires ADR/amendment: yes, and it would change the evaluation unit.
- Changes the G5 contract: yes, fundamentally.

**Argoverse 2** (CC BY-NC-SA 4.0, 1,000 sensor scenarios, 30 categories, 3D cuboids):
- Annotation compatibility: 3D boxes and tracks, but street-driving scenes, not object-centric single objects; categories are vehicle/pedestrian/cyclist.
- Class compatibility: disjoint from the CO3D object categories; would require a new ontology and new heads.
- Domain: autonomous-driving street scenes; extreme domain shift from object-centric studio captures.
- Licensing: CC BY-NC-SA 4.0 (non-commercial, share-alike) — same non-commercial restriction as CO3D plus share-alike on derivatives.
- Sequence-level split integrity: official train/val/test splits exist; test labels withheld (held-out evaluation must use the official server).
- Requires ADR/amendment: yes.
- Changes the G5 contract: yes (dataset, domain, categories, evaluation server).

**Conclusion on datasets:** uCO3D is the only candidate that preserves the
object-centric, sequence-level, mask-supervised character of the existing
contract while improving instance diversity and licensing. COCO and Argoverse 2
would require normative amendments to the evaluation unit or domain. None is
automatically permitted; each requires an ADR and (for COCO/Argoverse) an
amendment.

---

## 5. Training and calibration protocol (specification only — no training performed)

### 5.1 Training each supported head

- **Supported now (on permitted data):** category head, given the mask link
  (Section 3.1) and a frozen split. Objectness/detection head can be trained on
  a constructed single-object domain (target present vs. background crops) with
  documented construction rules. These are the only heads with a defensible
  training signal on permitted data today.
- **Supported only after acquisition:** box, mask, geometry-uncertainty heads
  (require mask PNGs and the derived box labels).
- **Not supportable on CO3D without new labels:** color, real visibility,
  existence/detection-probability, association, multiview geometry.
- **Training rules:** train sequences only; validation sequences must not be used
  for gradient updates or model selection beyond early stopping logged as a
  hyperparameter; test sequences never opened. Feature caching must record
  source sequence, frame number, encoder version, preprocessing version, and
  manifest hash for every cached feature.
- **Class imbalance:** category is 50/50 apple/bottle in train (240/240) plus
  banana (240) if included; report per-class metrics and macro averages;
  use stratified resampling at the sequence level, never frame level.
- **Missing labels:** frames without a matching annotation (14 banana frames)
  are excluded from the relevant head's training set and counted in the report;
  they are never imputed. A head with insufficient support is reported as
  underpowered, not dropped silently.
- **Unsupported outputs:** color, real visibility, existence, association,
  multiview geometry remain `UNCALIBRATED` / unimplemented and cannot emit
  factors. They are not trained and not evaluated.

### 5.2 Validation-only calibration fitting

- Fit each calibration artifact on validation sequences only, per
  `CalibrationArtifact.fit` (which raises if `fit_split != "validation"`).
- Record per artifact: head, method, parameters, fit split, dataset-manifest
  hash, checkpoint hash, ontology version, calibration version, class
  vocabulary, metrics (NLL, Brier, ECE-15, reliability, class ECE,
  worst-class ECE), and creation timestamp.
- Freeze artifact bytes and SHA-256 before test access.
- Continuous heads (box, mask, geometry) have no categorical artifact
  mechanism in the current code (`UNCALIBRATED_CONTINUOUS` status only);
  Gaussian NLL/coverage calibration must be added before any box/mask/geometry
  claim. This is a code prerequisite, not a data prerequisite.
- No uncalibrated softmax is inserted as a likelihood (factor compiler refuses).

### 5.3 Held-out sequence-level evaluation

- Evaluate once on the held-out test split (apple 64, bottle 63, banana 58 frames;
  30 sequences) after all artifacts are frozen.
- No refitting, no threshold adjustment, no re-running.
- Report per-category and per-condition breakdowns.
- Bootstrap: 1,000 sequence-level resamples; paired bootstrap for baseline
  differences; underpowered strata reported as underpowered.

### 5.4 Calibration artifact generation, versioning, and hashes

- Artifact file: canonical JSON (sorted keys, compact separators) + trailing
  newline, written atomically.
- Hash: SHA-256 of canonical bytes (`canonical_sha256()`).
- Version: `calibration-v1:<head>:<method>:<hash[:12]>`.
- Registry: `CalibrationRegistry` immutable-by-convention; `with_artifact`
  returns a new registry.
- All artifacts stored under a versioned directory with a manifest listing
  artifact path, hash, fit split, manifest hash, checkpoint hash.

### 5.5 Leakage prevention

- Sequence-disjoint splits already verified (0 overlap train/val/test).
- Test sequences are never opened during training, calibration, or threshold
  discussion.
- Exact-duplicate frames exist only in the test partition (6 frames, one
  cross-category); train/val are duplicate-free, so no exact-duplicate leakage.
- Feature caches must be keyed by (sequence_id, frame_number, encoder_version,
  preprocessing_version, manifest_hash); a cache built from a different manifest
  hash is invalid.
- Calibration artifacts record the manifest hash they were fitted on; an artifact
  whose manifest hash does not match the evaluation manifest is invalid.
- No frame-level resampling for statistics; sequence is the unit.

---

## 6. Metric feasibility

For every existing G5 metric, required ground truth, exact calculation,
evaluation population, unit of analysis, uncertainty treatment, artifact
provenance, and computability today.

| Metric | Required ground truth | Exact calculation (as implemented) | Population / unit | Uncertainty | Artifact provenance | Computable today? |
|---|---|---|---|---|---|---|
| Detection AP50 | Detection boxes + labels (target present frames) | Mean average precision at IoU ≥ 0.50; requires a detection evaluator (not implemented) | Held-out sequences; sequence-level bootstrap | 1,000 sequence-level resamples | Trained detection head + encoder version + manifest hash | **No** — no detection evaluator, no trained head, no box labels |
| Box median IoU | Box targets | Median IoU between predicted and target boxes | Held-out sequences | Sequence-level bootstrap | Trained box head | **No** — no box targets locally |
| Mask mean IoU | Mask targets | Mean IoU between predicted and target masks | Held-out sequences | Sequence-level bootstrap | Trained mask head | **No** — no mask PNGs locally |
| Category top-1 accuracy | Object-level category labels (via mask link) | Argmax accuracy of category head | Held-out sequences | Sequence-level bootstrap | Trained category head + calibration artifact | **Partially** — labels exist at sequence level; object-level link requires masks |
| Color top-1 accuracy | Color labels | Argmax accuracy | Held-out sequences | Sequence-level bootstrap | Trained color head | **No** — no labels |
| Visibility macro-F1 | Visibility labels | Macro-averaged F1 over 4 visibility classes | Held-out sequences | Sequence-level bootstrap | Trained visibility head | **No** — synthetic only |
| Factor ECE (15 bins) | Categorical labels | `_ece_binary` on confidence vs. correctness, 15 equal-width bins (implemented in `calibration.py`) | Validation (fit) / test (eval) | Sequence-level bootstrap | Validation-fitted calibration artifact | **Partially** — code exists; no fitted artifact |
| Factor Brier score | Categorical labels | Mean squared error of probability vs. one-hot (implemented) | Validation / test | Sequence-level bootstrap | Validation-fitted artifact | **Partially** — code exists; no fitted artifact |
| Factor NLL | Categorical labels | Negative log likelihood of chosen class (implemented) | Validation / test | Sequence-level bootstrap | Validation-fitted artifact | **Partially** — code exists; no fitted artifact |
| Worst-class ECE | Categorical labels | Max over classes of per-class ECE (implemented) | Validation / test | Sequence-level bootstrap | Validation-fitted artifact | **Partially** |
| Reliability curve | Categorical labels | Per-bin confidence vs. accuracy, 15 bins (implemented) | Validation / test | Sequence-level bootstrap | Validation-fitted artifact | **Partially** |
| Geometry NLL/coverage | Box residuals | Gaussian NLL and coverage of predicted box distribution | Held-out sequences | Sequence-level bootstrap | Continuous calibration (not implemented) | **No** |

**Summary:** the categorical calibration metrics (ECE, Brier, NLL, worst-class
ECE, reliability) have a working implementation in `rhan_atlas/perception/calibration.py`
and need only a validation-fitted artifact and labels. The detection, box, mask,
color, visibility, geometry, and association metrics have **no implementation at
all** in the repository (no evaluator, no metric code). That is a concrete
implementation gap, not just a data gap.

---

## 7. Data-access boundaries (preserved)

- Permitted: Stage 1B / Stage 1C **development** records only (train + validation
  sequences). The manifest governs 767 apple/bottle records; banana development
  records (320 frames) are permitted only if a banana manifest is added with the
  same sequence-disjoint discipline.
- Excluded: Stage 1C test partition (127 apple/bottle frames + 58 banana frames),
  Stage 1D confirmatory data, any new dataset without an ADR.
- `camera_name` is null everywhere; no filename-derived provenance is permitted.
- Test data must not be opened until encoder/head/calibration artifacts are
  frozen. No threshold tuning on test.
- No excluded test or confirmatory partition was accessed for this proposal.
- CO3D v2 is CC BY-NC 4.0 (non-commercial, attribution). Argoverse 2 is CC
  BY-NC-SA 4.0 (non-commercial, share-alike). uCO3D is CC BY 4.0. COCO
  annotations are CC BY 4.0 but images are Flickr-licensed. None of these licenses
  is automatically compatible with any commercial intent; the project's
  non-commercial status must be confirmed before any acquisition.
- The Stage 1 gate recorded "model training: not authorized" as a blocker; head
  training therefore requires an explicit authorization record (supervisor /
  institutional approval) before it begins, even on permitted data.

---

## 8. Proposed closure paths

### Path A — G5 achievable with currently permitted data

**Scope:** category head (3 classes) + constructed single-object detection head
+ synthetic visibility (reported as synthetic only) + categorical calibration
on the permitted development split. Box, mask, color, real visibility, existence,
association, and multiview geometry remain out of scope (reported as unsupported,
not evaluated, not passed).

**Work required:**
1. Add a banana manifest (or exclude banana) and reconcile 767 vs 1,145.
2. Freeze the development split (already sequence-disjoint; document it).
3. Train the category head on train sequences; fit calibration on validation.
4. Train the detection head on the constructed single-object domain; document the
   construction rule and negatives.
5. Fit category calibration artifact; freeze bytes + SHA-256.
6. Run the detection-only baseline (objectness + box from detection) and the
   prior-only categorical reference.
7. Run held-out evaluation once; report AP50 (or the preregistered
   baseline-relative gate), category top-1, ECE-15, Brier, NLL, reliability,
   worst-class ECE, with 1,000 sequence-level bootstrap intervals.
8. Report color, visibility, box, mask, geometry, existence, association,
   multiview geometry as unsupported/not evaluated.

**Risks:** category task may saturate (Stage 1B baselines reached 100% test
accuracy on 3 classes); the constructed detection domain is not a real
multi-object detection benchmark; AP50 may be uninformative; the
0.40-vs-0.80 mask gap remains unresolved; color/visibility/existence claims
remain impossible.

**Evidence needed to pass:** trained category + detection checkpoints with
hashes; validation-fitted calibration artifact with hash; one held-out
evaluation report with bootstrap intervals; ablation results; manifest hash.

### Path B — G5 achievable after an explicitly approved additional acquisition

**Scope:** Path A plus box and mask heads, on the same CO3D data, by acquiring
the annotation archives and mask PNGs that already exist upstream.

**Work required:**
1. Obtain supervisor/institutional approval for a bounded, category-limited
   acquisition of `frame_annotations.jgz`, `sequence_annotations.jgz`, and mask
   PNGs for apple, bottle, and banana development sequences only (no test
   sequences, no new categories).
2. Verify the filename/annotation join (frame_number mismatch) and record the
   unmatched frame count.
3. Derive box labels from masks with a declared threshold; record the derivation
   as a derived annotation, not a native label.
4. Train box and mask heads on train sequences; fit continuous (Gaussian
   NLL/coverage) calibration on validation.
5. Add continuous calibration artifact support to `calibration.py` (code change,
   requires its own verification).
6. Run detection + box + mask evaluation with the proposed thresholds, after
   approving and freezing them (including reconciling 0.40 vs 0.80).
7. Report geometry uncertainty calibration.

**Risks:** acquisition approval may be denied; storage (mask PNGs are small but
the category archives are 66–117 GB compressed); the derived-box quality depends
on mask quality; occlusion is unlabeled; visibility remains synthetic; color and
existence remain unsupported.

**Evidence needed:** acquisition approval record; manifest v2 with box/mask
provenance and derivation parameters; trained box/mask checkpoints; continuous
calibration artifacts; held-out evaluation report.

### Path C — G5 not achievable under the existing contract without a normative amendment

**Scope:** acknowledge that the following cannot be delivered on CO3D or on the
current contract, and require an amendment before they can be claimed:
- Color family (no labels; not a source requirement).
- Real visibility (synthetic only).
- Existence / detection probability (no model, no labels).
- Entity association IDF1 ≥ 0.80 (no instance IDs or multi-object tracks).
- Multiview geometry reprojection ≤ 2% (banana pose only; requires
  preregistration and an evaluation population).
- The 0.40 vs 0.80 mask IoU reconciliation.
- COCO/Argoverse 2 as primary datasets (would change the evaluation unit or
  domain).

**Work required:** an ADR + amendment that either (a) removes these from the G5-v1
scope with a documented justification (keeping the ambitions deferred to a later
ontology version), or (b) specifies the supervision source, annotation protocol,
and evaluation population for each. Either way, the amendment must precede test
access.

---

## 9. Unresolved decisions

| ID | Decision | Why it is unresolved |
|---|---|---|
| D-01 | Does G5-v1 include banana (requires a banana manifest)? | Banana has no manifest or hash record; must be either admitted with a manifest or excluded. |
| D-02 | Is the constructed single-object detection domain an acceptable basis for the AP50 ≥ 0.70 source target, or should the preregistered baseline-relative gate be used? | Source permits either, but the choice must be frozen before evaluation. |
| D-03 | Mask mean IoU: 0.40 (proposal) vs 0.80 (source P2). | Normative gap; cannot be resolved by this investigation. |
| D-04 | Color family: keep in ontology v1 as unsupported, or move to a future ontology version? | No labels exist; source does not require color. |
| D-05 | Real visibility: keep synthetic-only, or fund annotation? | No 4-class ground truth exists. |
| D-06 | Existence/detection-probability model: in or out of G5-v1? | Ontology prohibits compiling `entity_present` without it; no labels. |
| D-07 | Association IDF1 ≥ 0.80: evaluate on CO3D (impossible) or defer? | No instance IDs. |
| D-08 | Multiview geometry: include banana-only gate, or defer? | Pose available for 378 frames only. |
| D-09 | Sample-size plan: adopt or replace the Forge 1 pp estimate (REPORTED/UNVERIFIED)? | Requires a pilot and a frozen power calculation. |
| D-10 | Head-training authorization: is the Stage 1 "model training not authorized" gate superseded? | Must be recorded before training begins. |
| D-11 | uCO3D as a future primary dataset: ADR needed before any acquisition. | Licensing and ontology impact. |
| D-12 | COCO/Argoverse 2: confirm they are out of scope for G5-v1 (they change the evaluation unit/domain). | Requires explicit decision. |

---

## 10. Exact next steps

1. Record this proposal in the validation log and acceptance matrix as
   "C2 closure proposal complete; G5 still NOT RUN" (documentation status only,
   no gate advancement).
2. Resolve D-01 (banana manifest) — either add a banana manifest with content
   hashes and a sequence-disjoint split, or exclude banana from G5-v1.
3. Resolve D-03 and D-02 (mask IoU reconciliation; detection gate choice) by
   explicit decision, not by editing thresholds silently.
4. Obtain head-training authorization (D-10) and, if Path B is chosen, acquisition
   approval (Section 7).
5. If Path A is approved: implement the detection evaluator and the constructed
   detection domain; train category + detection heads; fit the category calibration
   artifact; run the held-out evaluation once.
6. If Path B is approved: acquire annotation archives + mask PNGs for development
   sequences only; add continuous calibration support; train box/mask heads; run
   evaluation.
7. Update the manifest, calibration artifacts, and a G5 evaluation report with
   hashes; only then may G5 be marked PASS or FAIL.
8. Do not start Wave 4. Wave 4 remains blocked on G3 PASS, G4 PASS, and G5 PASS.

---

## 11. Metric and statistical notes (limitations)

- The Forge 1 pp sample-size estimate (≈1,300) is REPORTED/UNVERIFIED and must
  not be used as an automatic requirement; a Wave 3 pilot and a frozen power
  calculation are required.
- Category has only 3 classes and 30 test sequences; the top-1 gate of 0.60 may
  be statistically weak at this sample size. If a stratum is underpowered, report
  it as underpowered rather than treating frames as independent.
- Detection AP on a constructed single-object domain measures constructed-domain
  performance, not real-world detection; it must be labeled as such and cannot be
  extrapolated.
- Visibility macro-F1 is synthetic-only evidence and cannot be reported as a
  real-data result.
- Color top-1 has no valid labels; reporting any number would be fabricated.
- No detection/box/mask metric code exists in the repository; implementing it is
  a prerequisite, not a formality.

---

## 12. Ambition-retention register (all 16 retained)

| # | Ambition | Status | G5 relevance |
|---|---|---|---|
| 1 | Probabilistic temporal perception (FL-RBPF) | Implemented; C1-C partial | G4 still FAIL; unaffected by this proposal |
| 2 | Independent exact verification | Complete for T≤2 | Unchanged |
| 3 | Assignment enumeration with tail certificates | Complete | Unchanged |
| 4 | Murty/branch-and-bound disjoint dispatch | Complete | Unchanged |
| 5 | Continuous 8-D UKF state | Complete (C1-A) | Unchanged |
| 6 | Fixed-lag smoothing | Implemented; unverified vs exact smoother | Unchanged |
| 7 | Boundary checkpointing | Partial (RNG resume fixed in C1-C) | Unchanged |
| 8 | Visual encoder identity (DINOv2 ViT-B/14) | Complete (identity verified) | Frozen; unchanged |
| 9 | Detection/box/mask/color/visibility heads | Not started | This proposal specifies the supervision and training path |
| 10 | Factor calibration (ECE ≤ 0.05) | Not started | This proposal specifies the calibration protocol |
| 11 | G5 held-out evaluation | NOT RUN | This proposal defines what evidence would allow PASS |
| 12 | Evidence integration | Complete (Wave 1) | Unchanged |
| 13 | Audit/serialization/config immutability | Complete | Unchanged |
| 14 | Runtime config & budgets | Complete | Unchanged |
| 15 | Synthetic acceptance (G6-S) | Proposed (C3) | Unchanged; not started |
| 16 | Real-data acceptance (G6-R) | Blocked on G5 | Unchanged; still blocked |

No ambition is dropped, reduced, or marked complete by this proposal.

---

## 13. Sources consulted

- `RHAN-ATLAS/14_VALIDATION/WAVE_03_G5_EVALUATION.md` (`g5-eval-v1`)
- `RHAN-ATLAS/14_VALIDATION/WAVE_02_C2_G5_FEASIBILITY_AUDIT.md`
- `RHAN-ATLAS/14_VALIDATION/ACCEPTANCE_MATRIX.md`
- `RHAN-ATLAS/14_VALIDATION/WAVE_03_TRACEABILITY.md`
- `RHAN-ATLAS/14_VALIDATION/WAVE_04_READINESS_ASSESSMENT.md`
- `RHAN-ATLAS/03_PERCEPTION/VISUAL_ENCODER.md`, `VISUAL_ONTOLOGY_V1.md`
- `RHAN-ATLAS/10_TRAINING/DATA_AND_SUPERVISION.md`, `CALIBRATION.md`
- `RHAN-ATLAS/15_IMPLEMENTATION_ROADMAP/WAVE_03_PERCEPTION.md`
- `RHAN-ATLAS/17_RESEARCH_TRACEABILITY/CO3D.md`
- `RHAN-ATLAS/00_PROJECT_CHARTER/SOURCE_AUTHORITY/verbatim/RHAN_FULL_VISION_ARCHITECTURE_v0.4_source.txt` (§24)
- `RHAN-ATLAS/00_PROJECT_CHARTER/SOURCE_AUTHORITY/verbatim/AMENDMENT_1_1_SOLVER_REFINEMENT.md`
- `research/stage1b_evidence_integration_v1/STAGE1B_ACQUISITION_MANIFEST.json` (767 records, hash verified)
- `research/stage1b_evidence_integration_v1/STAGE1B_*` (data use, split audit, limitations, sample accounting)
- `research/stage1_dataset_gate_v2/*` (CO3D acquisition feasibility, identity schema, data-use approvals, dataset comparison, instance-disjoint proposal)
- `data/co3d/banana_extracted/banana/frame_annotations.jgz`, `sequence_annotations.jgz`, set lists (local audit)
- `rhan_atlas/perception/{ontology,heads,calibration,factor_compiler}.py`

## 14. Verification performed for this proposal

- Manifest integrity: 767/767 records present, hashes match; 0 missing, 0 bad.
- Sequence overlap: 0 across train/validation/test.
- Banana annotation coverage: 364/378 matched (96.3%); 14 unmatched.
- Duplicate-content frames: 6, all in the test partition (one cross-category).
- Local file counts: 1,145 JPEGs = 384 apple + 383 bottle + 378 banana.
- No model was trained; no calibration artifact was fitted; no test partition was
  opened; no threshold was changed; no Wave 4 work was started. G5 remains
  `NOT RUN`.
