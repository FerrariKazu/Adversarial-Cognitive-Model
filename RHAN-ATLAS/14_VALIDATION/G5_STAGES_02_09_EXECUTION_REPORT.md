# G5-v2 Closure Programme — Stages 2–9 Execution Report

**Date:** 2026-11-27
**Repository HEAD at start and end:** `92dc07ca5a14993d859e70ef0afd55b3624b8e35`
**G5 STATUS: NOT RUN** · **G3 PASS (unchanged)** · **G4 FAIL (unchanged)** · **U-01 OPEN** ·
**Wave 4 BLOCKED** · **ADR-016 PROPOSED** · **`g5-eval-v2` DRAFT** · **NOTHING FROZEN** ·
**NO COMMIT MADE**

> **Ordering note added 2026-11-27.** Stage statuses in this report are unchanged and accurate. The
> **execution order** in §6 is superseded by `14_VALIDATION/G5_CRITICAL_PATH_RECONCILIATION.md`: the
> power pilot now follows D-10 and training, and D-14 reservation/sealing now precedes training.
> Nothing in this report was edited to remove the original order; the superseded text is marked in
> place.

---

## 0. Summary

| Stage | Status | What exists now | What stops it |
|---|---|---|---|
| 2 — Evaluation semantics | **COMPLETE (decision package)** | `G5_V2_EVALUATION_SEMANTICS_DECISIONS.md`, S-01…S-11, measured sensitivity, 25 reference tests | S-01…S-11 are PENDING owner approval; nothing frozen |
| 3 — Normative transition | **BLOCKED (transition stopped)** | `ADR_016_APPROVAL_PACKAGE.md` with exact wording, procedure and signature block | D-01/D-10/D-11/D-14 unapproved; S-01…S-11 unapproved |
| 4 — Authorization audit | **COMPLETE (audit + requests)** | `G5_EXTERNAL_AUTHORIZATION_AUDIT.md`, `G5_AUTHORIZATION_REGISTRY.json`, registry tooling + 11 tests | no G5 authorization exists in any of the six categories |
| 5 — Supervision acquisition | **BLOCKED** | `G5_SUPERVISION_ACQUISITION_STATUS.md`; annotation/manifest/split/duplicate/derivation tooling + 18 tests | no `annotation_acquisition` authorization; no masks; no storage budget; rule unfrozen |
| 6 — Holdout | **PARTIAL** | `G5_HOLDOUT_EXPOSURE_AUDIT.md`, sequence-level exposure ledger (1,019 sequences), sealing tooling + 12 tests | D-14 unapproved; no custodian; holdout not constructed and not opened |
| 7 — Preregistration/power | **PARTIAL** | v2 freeze validation, unfrozen draft, power-inputs skeleton, 11 tests | no pilot inputs (no masks/training); n unresolved by design; no freeze |
| 8 — Head training | **BLOCKED** | exact exit criteria recorded | D-10 unapproved; no supervision; no frozen plan |
| 9 — Execute G5 | **BLOCKED** | exact exit criteria recorded | Stages 5–8 incomplete; no frozen artifacts |

**Net effect:** every preparation task that does not require institutional authorization, acquired
data, or a trained model has been completed and tested. The path to a defensible G5-v2 is now fully
specified, with its two decisive unknowns measured: the aggregation convention can move the gate
statistic by ~0.20 AP50 (2× the margin), and the sample size depends on a standard deviation that no
permitted data can currently estimate.

---

## 1. Stage 2 — Evaluation semantics decision package

**Status: COMPLETE as a decision package. Nothing approved, nothing frozen.**

**Deliverable:** `14_VALIDATION/G5_V2_EVALUATION_SEMANTICS_DECISIONS.md`
(SHA-256 `2ef90b5a8c0ce95a145acce98436102f7345db9e4fea68214944c74b5343fa21`).

Eleven ambiguities flagged by the independent audit are resolved into **candidate decisions S-01…S-11**,
not into normative text. For each: current code behaviour with file:line, current contract wording,
alternatives, measured consequences, recommendation, required approval, and the reference tests that
must exist before freezing.

| ID | Topic | Recommendation (NOT approved) |
|---|---|---|
| S-01 | AP integration | all-point (VOC 2010+), identical for both arms |
| S-02 | AP estimand | category-balanced macro of per-sequence AP50; pooled/micro diagnostic |
| S-03 | Empty GT / empty population | exclude GT-free sequences, require zero; empty population = error |
| S-04 | Tie-breaking | tied-threshold curve + canonical-id matching tie-break |
| S-05 | Candidate population | all 64 queries/frame, no threshold/NMS, count verified |
| S-06 | Calibration empty/failure | failure aborts; no-candidate sequences reported and excluded |
| S-07 | ECE acceptance | point ≤ 0.05 as gate; upper bound mandatory in report |
| S-08 | Brier acceptance | two-sided 95% interval entirely < 0; Δ = RHAN − prior |
| S-09 | AP50 interpretation | rule A: `LCB95(Δ) > M` |
| S-10 | Sample size | do not freeze n; pilot then margin-based calculation |
| S-11 | Frame identity | require non-null `frame_id`; raise when missing |

**Non-normative reference code** (not imported by the evaluator, not exported):

- `rhan_atlas/evaluation/ap_conventions.py` — all-point / 11-point / 101-point AP, macro/micro,
  category-balanced sequence mean, empty-GT conventions, tie groups.
- `rhan_atlas/evaluation/acceptance.py` — AP50 rules, percentile bounds, ECE point/bound, Brier
  one/two-sided, calibration empty-sequence policies.
- `rhan_atlas/evaluation/power.py` — `g5-paired-normal-approx-v1`, margin-based design, achieved
  power, MDE, clustering/exclusion inflation.

**Measured sensitivity (synthetic fixture, seed 5, 3 categories, 94 candidates, 68 GT, 17+1
sequences — evaluator illustration only, never G5 evidence):**

| Quantity | Value |
|---|---|
| All-point AP / 11-point / 101-point | 0.4633 / 0.4740 / 0.4659 |
| Pooled category-macro / sequence mean (excl. GT-free) / category-balanced | 0.4633 / 0.6612 / 0.5403 |
| Micro/global pooled AP | 0.6009 |
| Per-category AP (apple/bottle/cup) | 0.7884 / 0.4140 / 0.1875 |
| Mean over sequences incl. GT-free scored 0.0 | 0.6245 |
| Tie-order effect on a two-GT case | 0.500 vs 0.250 (same population) |
| ECE point / 95% upper bound | 0.3629 / 0.4232 |
| Brier Δ (RHAN − prior) / two-sided 95% CI | −0.0063 / [−0.0917, +0.0870] |
| Power: (Δ .20, M .10, sd .30) rule A / margin-free one-sided / two-sided | 56 / 14 / 18 |

**Tests:** `tests/test_rhan_atlas_g5_v2_semantics_reference.py` — **25 passing** (AP reproduces the
frozen evaluator; macro≠micro; pooled≠sequence mean; category-balanced estimand; tie-order dependence
and permutation invariance; ECE point vs bound; Brier sidedness; AP50 rule disagreement; power and
margin design; empty-GT effects; confidence-filter bias).

**Owner decisions required:** S-01…S-11 (S-10 also needs α, power, sd source, exclusion rate, design
effect). **Dependencies:** none further. **Exit criteria:** all eleven recorded with option, approver
and date; then transcribed into a normative contract.

---

## 2. Stage 3 — Normative transition (stopped)

**Status: BLOCKED by design. ADR-016 remains PROPOSED; `g5-eval-v2` remains DRAFT.**

**Deliverable:** `16_ARCHITECTURE_DECISIONS/ADR_016_APPROVAL_PACKAGE.md`
(SHA-256 `7a173c27a89deaa82b05297913861caa2e892ec775dfd9fdd64efa3d831ef3aa`).

The package contains:

- the four pending authorization decisions with exact approval wording, required evidence, and
  consequence of approval vs refusal;
- the eleven S-decisions, with the reasoning for recording them in a **successor ADR-017** rather than
  in ADR-016 (ADR-016 states it introduces no approval items beyond D-01…D-15);
- a seven-step transition procedure with actor and abort condition per step;
- seven prohibitions (no ADR-016 ACCEPTED, no edits to approved text, no post-hoc relaxation, no
  retroactive application, no unwritten approvals, no n without inputs, no synthetic evidence);
- a blank signature block — no pre-filled approvals.

**Tests:** none required (document only); consistency with ADR-016 verified by reading its
cross-reference table and decision review sections, not by assertion.

**What was deliberately not done:** ADR-016 status unchanged; no decision row flipped; no contract
header promoted; no evaluator change (S-04/S-11 would change behaviour and are unimplemented).

---

## 3. Stage 4 — Authorization audit and request package

**Status: COMPLETE as an audit. Every G5-relevant category remains ungranted.**

**Deliverables:**

- `14_VALIDATION/G5_EXTERNAL_AUTHORIZATION_AUDIT.md`
  (SHA-256 `7096c2c5c1b61a41e417cb0623d0055133e4546fcd974c62f5e1a69b803bd439`)
- `14_VALIDATION/G5_AUTHORIZATION_REGISTRY.json`
  (SHA-256 `d34394ebb8cdfcb63ecbbd780a7c91a215fad9a091096f539715b6cf1e641184`)
- `rhan_atlas/governance/authorization.py` (SHA-256 `4e97628f7c9c75f4c2694317731cc57292ea4a239a1f239f41896a9e21023d1b`),
  `rhan_atlas/governance/__init__.py`

**Existing instruments audited:** Stage 0B ImageNetV2 data use and execution approval; Stage 1C
acquisition authorization (bounded, explicitly excluding training and test evaluation); Stage 1C
final-evaluation receipt (one-time, consumed, 100 sequences/522 images); Stage 1D M1 verbal
institutional approval; Stage 1D M2 pilot authorization (explicitly excluding final training and
confirmatory construction); CO3D v2 licence CC BY-NC 4.0 (LICENSE fetched 2026-11-24).

**Findings:**

1. **No instrument covers annotation/mask acquisition**, training for G5, or holdout construction.
   Stage 1C and 1D exclude training in writing.
2. **The data-use record contradicts itself:** the M1 verbal approval records institutional approval
   as CONFIRMED, while `stage1d_preregistration_closure_v1/data_use_approval_register.csv` records
   CO3D data use as **pending**. The approving authority's name and the approval date are unrecorded,
   and no written instrument exists. Recorded as a conflict, not resolved by choosing a side.
3. **Storage is committed elsewhere:** Stage 1C has ≈99.8 MB headroom under a 1.4 GB cap; Stage 1D has
   a 7 GB cap with an audited opening balance; no line exists for masks, manifests, checkpoints or a
   sealed holdout.

**Six separate categories, current status:** `data_use` PARTIAL/CONFLICTED · `annotation_acquisition`
NOT RECORDED · `model_training` DENIED · `confirmatory_holdout` DENIED/NOT RECORDED ·
`dataset_licensing` RECORDED (licence fact, not permission) · `storage` PARTIAL/INSUFFICIENT.

**Ready-to-send requests:** R-01 (data use + storage), R-02 (annotation/mask acquisition, required by
approved D-15 and not covered by any decision ID), R-03 (training), R-04 (holdout). Not sent.

**Tests:** `tests/test_rhan_atlas_governance_authorization.py` — **11 passing**: six categories
separate; attribution/evidence required; absence is not approval; one category never satisfies
another; expiry; explicit denial; scope naming; publication/upload not implied; canonical round-trip;
unknown fields rejected.

**Why the registry is empty:** transcribing the existing narrow instruments would let tooling read
"granted" for categories they do not cover, and would require inventing the missing approver fields.
The registry therefore truthfully reports `not_recorded` for every category.

---

## 4. Stage 5 — Supervision acquisition

**Status: BLOCKED. No authorization, no masks, no acquisition performed.**

**Deliverable:** `14_VALIDATION/G5_SUPERVISION_ACQUISITION_STATUS.md`
(SHA-256 `f558e4ecdaf5feafb960347d9d654cbcc1d394598f4f71d1b33ca116439bb41a`).

**Local inventory:** `data/co3d/stage1b_images` = 767 JPEGs, images only; `data/co3d/banana_extracted/
banana` = licence, batches, set lists, `frame_annotations.jgz`, `sequence_annotations.jgz`, **no
masks, no images**; no mask store anywhere; `stage1d_m4_dataset_v1/sealed_test_manifest.json` =
`{"status": "not_constructed"}`.

**Tooling** (`rhan_atlas/data/annotation_pipeline.py`, SHA-256
`7cd8586a5be7ae599ba2dcff812e4aab43aa9d514e08145832ffca19fecadd78`), 18 tests:

- `derive_box` — strict threshold, tight half-open box, rejects NaN/out-of-range/empty/degenerate;
  provenance always `derived`;
- `BoxDerivationRule` — candidate `mask-bbox-v1` (`threshold 0.5`, `min_area_px 1`), `frozen=False`,
  and `require_frozen()` raises while it is a candidate;
- `AnnotationRecord` — mandatory `frame_id` (S-11), 64-hex hashes, derived boxes must carry a rule
  hash, provenance restricted to `native`/`derived`;
- `match_annotations_to_frames` — exactly one annotation per frame; missing supervision raises (no
  empty boxes); orphan/duplicate raises;
- `build_annotation_manifest` / `verify_annotation_manifest` — canonical root over sorted records,
  subject, partitions, exclusions; refuses empty manifests, excluded-but-present sequences, and split
  violations;
- `audit_sequence_disjoint_splits`, `audit_duplicate_content` (cross-partition vs within-partition);
- `require_acquisition_authorization` — subject-specific gate; a licence or data-use record does not
  satisfy it; no override.

**Why blocked:** R-02 not granted; box rule not frozen; no storage budget. Steps 3–9 of the pipeline
have not run. No synthetic mask is presented as supervision.

---

## 5. Stage 6 — Exposure audit and holdout sealing

**Status: PARTIAL — audit complete, ledger built, tooling tested; holdout NOT constructed and NOT
opened.**

**Deliverables:**

- `14_VALIDATION/G5_HOLDOUT_EXPOSURE_AUDIT.md`
  (SHA-256 `0989db61ff6954cd6a27b6a59a48a71b1bebf47112701eb21bde339789f3c850`)
- `14_VALIDATION/G5_HOLDOUT_EXPOSURE_LEDGER.json`
  (SHA-256 `3ededb057aa8ffae7523236e8b9ea0c2bd4079a5b1c1025c71e08a4ff65c43f8`;
  content root `043c72fadaf1fa599744472772cc990b8ecc61bad81d8982e85bf79e6d3e7fad`)
- `rhan_atlas/data/holdout.py` (SHA-256 `205976764448b1e1a8be7f5325dc2b53a69576656ddfd290b8e07a94d9a18820`)

**Exposure (complete, not test-only):**

| Partition | Sequences | Frames | Use |
|---|---:|---:|---|
| Stage 1B | 100 | 767 | feature extraction + evidence integration (train/val/test) |
| Stage 1C | 499 | 3,866 members (3,714 accepted) | checkpoint training, model selection, locked test evaluation (100/522 accessed) |
| Stage 1D pilot | 500 | 4,000 | feature extraction + frozen-model diagnostic inference (12,000 predictions) |
| **Union** | **1,019** | **8,545** | all 10 categories |

Overlaps: Stage 1B∩1C = 79 sequences / 87 frames; Stage 1B∩pilot = 1 sequence / 1 frame; Stage
1C∩pilot = 0. Test-partition-only exposure is 120 sequences / 649 frames.

**Findings recorded:** every locally acquired CO3D sequence is exposed, so no local sequence can
confirm; the quarantined sequence `12_104_640` was used in the pilot (quarantine not propagated);
ADR-016's "30 sequences, 185 frames" and the narrower "120/649" both understate exposure, the latter
being test-only.

**Tooling tests:** `tests/test_rhan_atlas_holdout.py` — **12 passing**: overlap detection by
partition; test-only tracking; content-addressed root; sealing refused without authorization, without
a preregistration hash, with exposed sequences, with duplicate/anonymous frames; tamper detection;
placeholder cannot be opened; single-use opening with access log; preregistration and authorization
checks; the generated ledger matches the audited figures including the quarantine invariant.

**Documented limitation:** `open_holdout` returns an access entry but does not persist it; single-use
depends on the custodian writing `mark_opened` under a lock before releasing data. A custodian
procedure is required at Stage 6 exit and is not in place.

---

## 6. Stage 7 — Preregistration strengthening and power

**Status: PARTIAL — freeze mechanism complete, artifact not frozen, n unresolved.**

**Deliverables:**

- `14_VALIDATION/G5_PREREGISTRATION_AND_POWER_STATUS.md`
  (SHA-256 `3c02105782706c999800f49c4226d5e672f1ca72bc72f727bf00912692cc7514`)
- `14_VALIDATION/G5_PREREGISTRATION_DRAFT.json`
  (SHA-256 `0f32410caec6e4ad09a280344ac42336f19485c6b9756e2b144375970be08cbb`)
- `14_VALIDATION/G5_POWER_INPUTS_SKELETON.json`
  (SHA-256 `f28badd687c452c1c2486f05a8e247189983f5c35f7ccdc6e3ba976cf1d234ce`)
- `rhan_atlas/evaluation/preregistration.py` (`G5V2PreregistrationRecord`; SHA-256
  `4bb480c198ef2ca9d994ea661b0008955a800f6e6c51e30bca62ad5ae6a93023`)

**Strengthening:** a frozen v2 record must now name one allowed value for each of nine conventions,
state `sample_size_status` as `resolved` (positive integer + power model version) or `unresolved`
(null + recorded reason), and supply a complete analysis plan (9 keys), metric definitions, model
identity and dataset identity, in addition to the inherited margin/inputs/holdout/comparator/artifact
requirements. Post-freeze modification is rejected and `verify_unchanged()` checks the canonical hash.

**Draft artifact:** explicitly `frozen: false`, `conventions_approved: false`, `sample_size: null`,
with a `missing_before_freeze` list. It is a template, not a preregistration.

**Power:** `g5-paired-normal-approx-v1`; margin-free two-sided and margin-based one-sided formulas;
assumptions stated. Illustrative table only. **Sidedness correction:** at matched one-sided α the
margin-free requirement for (Δ .20, sd .30) is 14, not 18, so the margin alone accounts for 42
sequences (56 vs 14).

**Why n is unresolved:** the sd of paired per-sequence ΔAP50 requires a pilot with mask supervision
and a trained candidate; neither exists. Forge ≈1,300 remains REPORTED/UNVERIFIED and is recorded as
a rejected input; the Stage 1D McNemar discordance table is recorded as the wrong quantity (binary vs
continuous).

**Tests:** `tests/test_rhan_atlas_preregistration_v2.py` — **11 passing**.

---

## 7. Stage 8 — Head training and calibration artifacts

**Status: BLOCKED.**

**Exit criteria (none satisfiable today):**

1. D-10 recorded: training and validation-only calibration fitting authorized, with compute and
   storage budget and checkpoint retention.
2. Stage 5 complete: mask-derived boxes under a frozen rule, verified manifest, split and duplicate
   audits passed.
3. Stage 7 complete: frozen preregistration naming conventions, analysis plan, n, and identities.
4. Frozen candidate and comparator artifacts with hashes, plus a calibration artifact fit on
   validation sequences only and recorded with the fitting-population manifest hash.
5. No use of any sequence in the 1,019-sequence exposure ledger for model selection of the G5
   candidate; no use of the holdout at all.

**Blockers:** D-10 denied in writing by prior instruments; no supervision; no frozen plan; no
artifact budget. **Nothing was trained. No checkpoint was created or modified.**

---

## 8. Stage 9 — Execute G5

**Status: BLOCKED.**

**Exit criteria (none satisfiable today):**

1. Stage 2 decisions recorded and `g5-eval-v2` normative with a recorded hash.
2. Stage 5 manifest and Stage 6 sealed holdout verified, unopened, with custodian and access ledger.
3. Stage 7 artifact frozen, with a resolved n or an owner-recorded decision to proceed otherwise
   (which would weaken the design and must be explicit).
4. Stage 8 artifacts frozen with hashes embedded in the preregistration.
5. One execution, one report, PASS/FAIL strictly per rule A, ECE point gate with bound reported, and
   Brier two-sided interval below zero; any infrastructure failure recorded as a deviation, not
   silently re-run.

**Blockers:** all of the above. No G5 report exists. **G5 remains NOT RUN.** No number in this
document is a G5 result.

---

## 9. Cross-stage findings and corrections

1. **Manifest baseline:** `MANIFEST.sha256` had 242 entries with **2** mismatches
   (`CONSISTENCY_REPORT.md`, `MASTER_SPECIFICATION.md`), not 3. Regenerated and re-verified at the end
   of this work.
2. **Exposure understatement:** historical RHAN text ("30 sequences, 185 frames") and this programme's
   earlier working figure ("120 sequences, 649 frames") both understate exposure. Complete figure:
   **1,019 sequences / 8,545 frames**, because training/validation and the 500-sequence pilot are
   exposure. This materially changes D-14: no local CO3D sequence can be a holdout.
3. **Quarantine not propagated:** `12_104_640`, quarantined for near-duplication in Stage 1C, was used
   in the Stage 1D pilot (8 frames). Recorded, not edited.
4. **Data-use conflict:** M1 verbal approval (CONFIRMED) vs data-use register (pending). Requires one
   reconciled record; not resolved here.
5. **ADR-016 identifier mapping:** owner-level D-11 is uCO3D, not mask acquisition. Mask acquisition
   is required by approved D-15 and has no owner-level ID; the governance tooling and audit reflect
   this, so no decision is mislabelled.
6. **Sidedness in power:** comparing a one-sided margin-based design with a two-sided margin-free
   design overstates the margin's cost by 4 sequences in the illustrative case; the matched comparison
   is 56 vs 14, and both numbers are now documented.

---

## 10. Files created or modified

**Created (documents and artifacts, under `RHAN-ATLAS/`):**

| File | Purpose |
|---|---|
| `14_VALIDATION/G5_V2_EVALUATION_SEMANTICS_DECISIONS.md` | Stage 2 decision package (S-01…S-11) |
| `14_VALIDATION/G5_EXTERNAL_AUTHORIZATION_AUDIT.md` | Stage 4 audit + requests R-01…R-04 |
| `14_VALIDATION/G5_AUTHORIZATION_REGISTRY.json` | registry state: zero records, all blockers explicit |
| `14_VALIDATION/G5_SUPERVISION_ACQUISITION_STATUS.md` | Stage 5 blocker record |
| `14_VALIDATION/G5_HOLDOUT_EXPOSURE_AUDIT.md` | Stage 6 exposure audit + sealing record |
| `14_VALIDATION/G5_HOLDOUT_EXPOSURE_LEDGER.json` | sequence-level exposure ledger (1,019 ids) |
| `14_VALIDATION/G5_PREREGISTRATION_AND_POWER_STATUS.md` | Stage 7 status |
| `14_VALIDATION/G5_PREREGISTRATION_DRAFT.json` | unfrozen template; not a preregistration |
| `14_VALIDATION/G5_POWER_INPUTS_SKELETON.json` | required-input structure, no values |
| `14_VALIDATION/G5_STAGES_02_09_EXECUTION_REPORT.md` | this report |
| `16_ARCHITECTURE_DECISIONS/ADR_016_APPROVAL_PACKAGE.md` | Stage 3 approval package |

**Created (code and tests, project root):**

| File | Purpose |
|---|---|
| `rhan_atlas/evaluation/ap_conventions.py` | non-normative AP/aggregation reference |
| `rhan_atlas/evaluation/acceptance.py` | non-normative acceptance-rule reference |
| `rhan_atlas/evaluation/power.py` | non-normative power arithmetic |
| `rhan_atlas/governance/__init__.py`, `authorization.py` | authorization records + blocker derivation |
| `rhan_atlas/data/__init__.py`, `annotation_pipeline.py` | mask→box, matching, manifests, audits |
| `rhan_atlas/data/holdout.py` | exposure ledger + sealed holdout |
| `tests/test_rhan_atlas_g5_v2_semantics_reference.py` | 25 tests |
| `tests/test_rhan_atlas_governance_authorization.py` | 11 tests |
| `tests/test_rhan_atlas_annotation_pipeline.py` | 18 tests |
| `tests/test_rhan_atlas_holdout.py` | 12 tests |
| `tests/test_rhan_atlas_preregistration_v2.py` | 11 tests |

**Modified:** `rhan_atlas/evaluation/preregistration.py` (added `G5V2PreregistrationRecord`,
`CONVENTION_CHOICES`, `ANALYSIS_PLAN_KEYS`; legacy class unchanged), `rhan_atlas/evaluation/__init__.py`
(exports). `ACCEPTANCE_MATRIX.md` and `VERIFICATION_LOG.md` updated with this stage's status and
checks. No historical result, ADR status, contract status, checkpoint, or threshold was changed.

---

## 11. Verification

Command (Python 3.10.12):

```bash
PYTHONPATH=".:/tmp/rhan_verify_venv/lib/python3.10/site-packages" python3 -m pytest \
  tests/test_rhan_atlas_g5_v2_semantics_reference.py \
  tests/test_rhan_atlas_governance_authorization.py \
  tests/test_rhan_atlas_annotation_pipeline.py \
  tests/test_rhan_atlas_holdout.py \
  tests/test_rhan_atlas_preregistration_v2.py \
  tests/test_rhan_atlas_g5_v2_evaluation.py \
  tests/test_rhan_atlas_g5_v2_independent_audit.py -q
```

Result: **123 passed**. Breakdown: 25 semantics reference + 11 governance + 18 annotation pipeline +
12 holdout + 11 preregistration v2 + 13 evaluation + 33 independent audit.

Manifest: regenerated under `RHAN-ATLAS/` and verified with `sha256sum -c MANIFEST.sha256`.

**Not run:** any acquisition, any training, any holdout access, any G5 execution, any threshold or
margin change. No gate advanced by documentation.

---

## 12. Guardrail conformance

| Guardrail | Result |
|---|---|
| All 16 ambitions retained | **PASS** — 9 capabilities deferred by ADR-016 remain deferred; nothing removed |
| G3 PASS unchanged | **PASS** — no G3 artifact touched |
| G4 FAIL unchanged, not obscured | **PASS** — no G4 report or threshold touched |
| G5 NOT RUN | **PASS** — no evaluation executed; every number labelled illustration |
| U-01 OPEN | **PASS** — dossier not cited as authority; no citation removal performed |
| Wave 4 BLOCKED | **PASS** — no Wave 4 work started |
| Synthetic tests never G5 evidence | **PASS** — stated in the decision doc, report and tests |
| Docs never advance evidence maturity | **PASS** — acceptance matrix records preparation, not a gate |
| A manifest is not permission | **PASS** — enforced in code and tested (licence/data-use cannot satisfy acquisition) |
| No invented labels, provenance, authorization, or approver | **PASS** — registry empty; missing names recorded as missing |
| No relaxed requirement | **PASS** — Brier two-sided retained; ECE point gate retained; margin M unchanged; alternatives labelled as relaxations |
| No historical result modified | **PASS** — no research artifact edited; the quarantine finding is recorded, not repaired |
| No commit | **PASS** — all changes uncommitted |

---

## 13. Critical path to a defensible G5-v2

```text
owner: S-01…S-11 + ADR-017  ──────────────┐
owner: D-01/D-10/D-11/D-14 + R-01…R-04 ────┤
                                           ▼
R-02 grant → Stage 5 acquisition → verified manifest + frozen box rule
                                           │
D-10 grant ────────────────► Stage 8 head training + validation-only calibration
                                           │
Stage 7 pilot (permitted dev data) → sd of paired ΔAP50 → frozen n + frozen preregistration
                                           │
D-14 grant → Stage 6 fresh upstream holdout → sealed, unopened, custodian, access ledger
                                           │
                                           ▼
                       Stage 9: one execution, one report, PASS/FAIL
```

Every arrow is currently blocked at its first node. The shortest plausible unblocking sequence is:
R-01/R-02 → Stage 5 → Stage 7 pilot → S-10 inputs → D-10 → Stage 8 → D-14 → Stage 6 seal → Stage 9.
D-11 (uCO3D) is not on this path; it is a future-dataset decision.

> **SUPERSEDED (2026-11-27).** The sequence above is wrong in two places and is retained only as
> the historical recommendation. `14_VALIDATION/G5_CRITICAL_PATH_RECONCILIATION.md` establishes that
> (a) the power pilot requires trained heads, so **D-10 and Stage 8 precede the pilot**, because the
> Stage 1D pilot produced classification predictions with no boxes and cannot estimate σ(ΔAP50); and
> (b) the confirmatory population must be **reserved and sealed before training**, not after Stage 8,
> so that development outcomes cannot influence which sequences are held out. Corrected order:
> R-01/R-02 → S-01…S-11 → Stage 5 → D-14 amendment → reserve/audit/seal holdout → D-10 → Stage 8 →
> pilot → n → freeze → Stage 9. The stage status table in §0 remains accurate.

---

## 14. Honest limitations

1. **No stage reached a gate.** Stages 2, 4 and the audit part of 6 are complete as *preparation*; that
   is not evidence about the model or the data.
2. **The sensitivity numbers are synthetic.** They show how much the conventions can move a result;
   they say nothing about RHAN's performance on CO3D.
3. **The power table is arithmetic on hypothetical inputs.** It cannot be used to justify a sample
   size.
4. **The holdout single-use property is not enforced end to end** until a custodian procedure persists
   the access log; this is documented, not glossed.
5. **The exposure ledger counts frames by `(sequence_id, frame_number)`.** Two manifests with different
   frame-numbering conventions would undercount; the three manifests use the same convention, and the
   union figure is recomputable from the ledger.
6. **ADR-016's exposure sentence remains inaccurate** until D-14 is recorded; it was not edited because
   it is a proposed ADR and the correction belongs to its owner review.

---

## Provenance

- `14_VALIDATION/WAVE_03_G5_V2_EVALUATION.md` (`g5-eval-v2` DRAFT)
- `14_VALIDATION/WAVE_03_G5_V2_INDEPENDENT_AUDIT.md`
- `14_VALIDATION/WAVE_03_G5_EXTERNAL_BLOCKERS.md`
- `16_ARCHITECTURE_DECISIONS/ADR_014_EXPERIMENTAL_POWER_PLANNING.md`,
  `16_ARCHITECTURE_DECISIONS/ADR_016_G5_SCOPE_RECONCILIATION.md` (PROPOSED),
  `16_ARCHITECTURE_DECISIONS/ADR_016_APPROVAL_PACKAGE.md`
- Exposure evidence: Stage 1B/1C/1D manifests and receipts named in `G5_HOLDOUT_EXPOSURE_AUDIT.md` §2.
- No commit. G5 NOT RUN.
