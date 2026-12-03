# G5 Pre-Execution Milestone Report — 2026-11-29

**Status:** PRE-EXECUTION MILESTONE COMPLETE · **G5 NOT RUN** · **NOTHING FROZEN** ·
**NO CUSTODIAN** · **NO TRAINING** · **NO HOLDOUT ACCESS** · **G4 FAIL (unchanged)** ·
**U-01 OPEN** · **Wave 4 BLOCKED** · **ADR-016 PROPOSED** · **No commit**

This report separates what is owner-approved, what is technically verified, what is ready for an
owner signature, what must wait for a custodian, and what still needs an owner decision. It does not
reclassify any open item as closed.

---

## 1. Owner-approved decisions

Recorded in `G5_OWNER_DECISION_RECORD_2026-11-28.md` §17, with the exact proposed scope preserved.

| ID | Approved decision |
|---|---|
| OD-D14-1 | Primary eligibility floor: **≥ 3 protocol-listed frames** |
| OD-D14-2 | Pre-declared sensitivity population: **≥ 6 protocol-listed frames**, reported alongside; not the primary estimand |
| OD-D14-3 | Exclude the ten `set_lists_manyview_test_0` sequences; preserve them as a documented protocol reserve |
| OD-D14-4 | Retain **all ten categories**; no category removed for feasibility |
| OD-D14-5 | Reopen n = 100–200 / 10–20-per-category; permit unequal per-category counts constrained by post-audit capacity, all-ten representation, development-only paired σ, and prospective power under S-02 / S-09 Rule A |
| OD-D14-6 | Stop condition: report the achievable MDE or obtain a separately authorised source; **no margin reduction, no α change, no category drop, no many-view admission** |

Recorded **separately**, per the owner's instruction:

- **R-04 reclassification approved** — the institutional-authorization aspect is covered by the
  professor permission; the custody and integrity controls (custodian, sealing, access ledger,
  one-shot opening, deviation policy, quarantine checks) remain as named prerequisites.
- **G4/G5 wording correction approved** — G4 FAIL blocks *claiming* a G5 PASS, not preparing or
  executing G5. G4 remains FAIL.

**Not approved and not changed:** ADR-016, `g5-eval-v2` text, S-02, S-03, S-09, the +0.10 margin,
the near-duplicate thresholds, the category set's statistical definition, H-2a, D-11 (uCO3D).

## 2. Technically verified and closed

| Item | Evidence |
|---|---|
| H-0 selection mechanics | 3-frame rule + generic `frame_floor`; 316 primary / 194 sensitivity / 124 at ≥ 8; pool root `3c0fa98b…0afc` |
| H-0 candidate integrity | `verify_h0_freeze_candidate` re-derives the full ranking and refuses `frozen: true`; 6 tests |
| Bootstrap type-I / power / reliability | 3,000 outer datasets at the boundary, 1,000 for power; Wilson intervals on every rate |
| Normal-approximation reconciliation | Simulated power is 1.5–4 pp **higher** at σ = 0.30–0.40 and up to 0.4 pp **lower** at σ = 0.20; the "upper bound" claim is withdrawn |
| Category-minimum finding | LCB coverage 0.903 (n=3), 0.929 (n=4), 0.914 (n=5), 0.927 (n=6), **0.951 (n=10)**; nominal coverage needs n ≈ 10 |
| Allocation finding | Starving bowl (3) / donut (4) drops Δ = +0.15 power from 0.865 to 0.665 |
| Comparator conformance | Prior-only is ADR-016-designated, contract-compatible, deterministic, exactly 64 per frame; scientifically a **floor**, not a localization competitor |
| Proposed image-conditioned comparator | Training-free frozen-DINOv2 patch-energy 8×8 grid; exactly 64 candidates/frame; 4 tests; **not approved, not wired** |
| Development supervision | 30 sequences across all ten categories and all three roles; 360 masks, 342 derived boxes; 8.10 MB against a 6 GiB cap |
| Split integrity | Sequence-disjoint; known same-object pairs enumerated and verified not to straddle; **0 cross-split content duplicates**; quarantine applied |
| Development manifests | Annotation root `ef6a88bc…6609` (342 boxes, 29 sequences); frame manifest `64adcf22…5d10` (342 frames); both verify |
| DINOv2 features | Verified checkpoint `0b8b82f8…8c73`; 116 frames, 0 failures; CLS 768 + 64×768 tile means; local repo `.cache/dinov2` |
| Evaluator frame-manifest dependency | Resolved: holdout-specific confirmatory manifest, not a missing evaluator artifact or development gap |
| Integrated evaluator audit | **387 passed**; evaluator manifest 29/29, root `0657f33b…6689`, still UNFROZEN |
| H-1/H-7 dependency | Separated in code: seal binds the selection commitment; `record_final_preregistration` binds H-7; opening refuses without H-7 |
| Repository manifest | `MANIFEST.sha256` regenerated, **309 entries**, every entry verifies |

## 3. Artifacts ready for owner freeze

| Artifact | State | What the owner does |
|---|---|---|
| `G5_H0_FREEZE_CANDIDATE.json` / `.md` | `FREEZE_CANDIDATE_PENDING_OWNER_SIGNATURE`, root `fab2fa6b…1c7aad` | sign the H-0 block; this fixes the floors, category set, many-view reserve, selection rule, salt, seed and full ranking |
| `G5_D14_DESIGN_AMENDMENT.md` | approved text, proposal history preserved | none — retained as the approved amendment |
| `G5_EVALUATOR_FREEZE_CANDIDATE.json` | UNFROZEN | approve freezing once the prerequisite hashes exist; not freezable today |
| `G5_COMPARATOR_AUDIT.md` | audit + two-option recommendation | choose Option A (prior-only primary + image-conditioned diagnostic) or Option B (co-primary, requires ADR amendment) |

**H-0 is the only artifact that can be frozen now.** The evaluator and preregistration cannot: they
need the H-7 hash, the sealed frame manifest and a trained model.

## 4. Items waiting for the custodian

| Gate | Waiting on |
|---|---|
| H-1 reservation | **named custodian**, signed H-0 hash, transcribed `confirmatory_holdout` record |
| H-2 near-duplicate audit | H-1; frozen H-2a thresholds; custodian to run it and release only per-sequence verdicts |
| H-3 sealing | H-2 outcome, custodian; binds the H-0 selection commitment |
| H-4 custody receipt | H-3, clear audit; custodian + owner |
| H-7 final preregistration | training + pilot (not custodian) |
| H-8 opening | H-7, custodian, one-shot token |

No H-1…H-4 step was executed. No confirmatory image, mask or label was read. H-2 was not run on the
real holdout.

## 5. Remaining owner decisions

1. **Sign H-0** (the freeze candidate above).
2. **Comparator decision** — Option A (recommended, no ADR change) or Option B (co-primary; requires
   ADR-016 amendment and a compound acceptance rule).
3. **D-10 / R-03 training authorization** — still recorded as pending; the professor permission
   covers the institutional aspect, but the operational record and compute envelope are not set.
4. **Transcribe R-01…R-04 and the professor permission** into the authorization registry with
   approver identity, role, date, instrument and scope. The tooling is fail-closed until then.
5. **H-2a threshold freeze** — the near-duplicate thresholds remain provisional.
6. **Final n (H-7)** — after training and the pilot; informed by the closure study's n ≈ 10-per-
   category reliability finding and the OD-D14-6 stop condition.
7. **D-11 (uCO3D)** — remains not approved; fallback only.

## 6. Exact prerequisites for beginning actual RHAN training

All of the following, in this order where dependencies demand:

1. **H-0 signed** — the selection commitment is frozen before any training outcome can influence
   holdout selection.
2. **Named custodian + transcribed `confirmatory_holdout` authorization record** — H-1 and H-3.
3. **H-1 reservation** by ID from upstream metadata only; **H-2** hash audit to a clear/excluded
   verdict; **H-3 seal** binding the H-0 commitment; **H-4 custody receipt**.
4. **D-10 / R-03 recorded** — permission to train detection heads and fit calibration on validation
   sequences only; frozen Stage 1C checkpoints untouched; compute and storage envelope stated.
5. **Frozen development inputs** — the mask→box rule approved (`frozen=True`), the train / calibration
   / pilot manifests frozen with hashes, and the comparator decision recorded.
6. **Comparator frozen under the same protocol** — candidate and comparator must be evaluated on the
   identical sealed population with identical pairing.
7. **Storage within the measured budget** — 2.109 GiB estimated for the full 1,017-sequence mask set;
   the bounded 30-sequence sample currently uses ~8.1 MB of masks and ~10.2 MB of images.

Training may **not** begin before items 1–6. The holdout must be reserved and sealed (1–3) before
training so development outcomes cannot influence selection. The pilot and final n (H-6/H-7) come
after training, never before.

---

## What this milestone did not do

No G5 execution; no holdout reserved, audited, sealed or opened; no confirmatory label, mask or image
read; no model trained or calibrated; no threshold, margin, estimand or category set changed; no
ADR-016 edit; no commit. G4 remains **FAIL**, G5 remains **NOT RUN**, U-01 remains **OPEN**, Wave 4
remains **BLOCKED**, ADR-016 remains **PROPOSED**, and all 16 ambitions remain committed.

---

## 4. Progress addendum — H-0…H-4 readiness work (2026-11-29, later in the same day)

Nothing in this addendum changes the conclusions of sections 1–3. It records additional executable
work performed under the owner-approved D-10 scope, with no commit, no freeze signature, no
custodian appointment, no seal, no opening and no training.

### 4.1 Track 1 — statistical validity resolution (completed)

- `rhan_atlas/evaluation/power_simulation.py` now draws from normal, skew-normal, Student-t and
  category-specific σ via `_draw_differences`; `simulate_lcb_coverage` handles unequal per-category
  allocations.
- `scripts/g5_statistical_validity.py` (run) + `G5_STATISTICAL_VALIDITY.json` (screening at 400
  resamples and confirmation at the frozen 1,000 resamples).
- `G5_STATISTICAL_VALIDITY_RESOLUTION.md`: type-I 0.092 at n = 3, 0.079 at n = 6, 0.058 at
  n = 10, 0.057 at the metadata pool (1,000 resamples); LCB coverage 0.900 → 0.936 → 0.947.
  Adopted a **per-category planning floor of 8** (preferred 10) for primary inference, with explicit
  stop conditions. S-09, S-02, the margin and the ten-category estimand are unchanged; more
  bootstrap repetitions were shown not to correct the n = 3 undercoverage.

### 4.2 Track 2 — H-0 verification, H-2a validation, H-1…H-4 package (completed)

- `scripts/g5_verify_h0_reproducibility.py` → `G5_H0_VERIFICATION.json`:
  `VERIFIED_REPRODUCIBLE_UNSIGNED`. Candidate root `fab2fa6…c7aad`, ranking `86154c4…91c8a`,
  316 primary / 194 sensitivity, seed `20261129`, salt `h0-category-stratified-random-rank-v1`,
  all three input hashes pass.
- `G5_H0_SIGN_OFF_PACKAGE.md`: exact signature block, custodian appointment fields, and the
  H-1…H-4 execution package with commands and preconditions.
- `scripts/build_reservation_draft.py` no longer invents a placeholder custodian; `--custodian` is
  required and placeholders are refused.
- `rhan_atlas/data/holdout_readiness.py` now allows `n_per_category=None`, reserving the whole
  surviving pool with `evaluation_subset_status = FULL_POOL_RESERVED; … DEFERRED TO H-7` (plus a test).
- `scripts/g5_h2a_threshold_validation.py` → `G5_H2A_THRESHOLD_VALIDATION.json` / `.md`:
  positive controls 0 misses with multi-crop pHash (max 2), 0 confirm-level false positives in 200
  negative pairs, DINOv2 negatives 0 confirm/review. Recommendation: freeze the §7 thresholds
  unchanged and add the multi-crop (0/5/10 %) pHash procedure.
- H-1, H-2, H-3, H-4 and D-10 training remain blocked on the owner inputs listed in section 8 of
  `G5_H0_SIGN_OFF_PACKAGE.md`.

### 4.3 Track 3 — comparator benchmark (completed)

- `scripts/g5_comparator_dev_benchmark.py` → `G5_COMPARATOR_DEV_BENCHMARK.json` / `.md`:
  160 validation frames, 40 sequences, 10 categories.
  Fixed 8×8 tiles: prior-only and patch-energy both AP50 0.000 (structurally cannot reach IoU 0.5).
  Flexible 64 boxes: patch-energy 0.027, DINOv2 prototype 0.164 (95 % CI 0.098–0.237).
  Recommendation: patch-energy is inadequate; a 64-query image-conditioned detector with box
  regression is recommended, with a specification and a stated blocker (supervision too small).

### 4.4 Track 4 — development expansion and rule freeze (completed)

- Supervision expanded to 60 sequences, 702 masks, 0 cross-split duplicates, 17.8 MB against a 6 GiB
  cap; estimated 122.4 MB before downloading.
- Images: 236 frames, 0 failures; DINOv2 features: 236 frames, 0 failures, checkpoint
  `0b8b82f8…8c73`.
- `scripts/g5_validate_mask_pipeline.py` now validates every mask (702 checked, 0 mismatches,
  max |Δ| 0.0) and rejects NaN/out-of-range/non-2-D/tiny masks.
- `scripts/g5_freeze_mask_box_rule.py` froze `mask-bbox-v1` (hash `9eb0087f…4d8e1`) and rebuilt
  the annotation manifest: 702 records, root `44abac08…06729`.
- `G5_DEV_EXPANSION_AND_FREEZE.md` records native-vs-derived provenance and the limitations
  (18 missing archive frames, one all-zero-mask sandwich sequence, 4-frame image cap).

### 4.5 Track 5 — evaluator source-freeze candidate (completed)

- `scripts/build_g5_evaluator_freeze_candidate.py` → refreshed `G5_EVALUATOR_FREEZE_CANDIDATE.json`
  separating the bound source group (15 sources, 12 conformance tests, 1 build config, 1 lock) from
  development fixtures (702 frames, 59 sequences) and the confirmatory frame manifest, which is
  `ABSENT_BY_DESIGN` and does not block a source freeze. Evaluator manifest verified 29/29.
- Evaluator frame-manifest dependency remains resolved as holdout-specific.

### 4.6 Track 6 — training readiness (completed, dry run only)

- `rhan_atlas/training/detector.py`: 64-query head (504,837 parameters), `l_det` with Hungarian
  matching, focal objectness + L1 + GIoU, `TrainingGate`, validation-only temperature guard.
- `scripts/g5_training_readiness.py` → `G5_TRAINING_READINESS.json`: deterministic forward pass,
  finite L_det, checkpoint round trip identical (hash `c50d9dcc…20b28c`), calibration guard
  refuses non-validation partitions, D-10 gate correctly closed in the current state.
- No optimizer step, no parameter update, no calibration fit, no training.

### 4.7 Verification

- Focused suite: **393 passed** (g5*, holdout, holdout_readiness, annotation_pipeline,
  preregistration_v2, exposure_reconciliation, training_readiness).
- New tests: `tests/test_rhan_atlas_training_readiness.py` (5).
- `MANIFEST.sha256` regenerated: **309 entries**.
- `verify_h0_freeze_candidate --check`: pass, root `fab2fa6…c7aad`.

### 4.8 Remaining blockers (finite list)

1. H-0 owner signature (section 1.2 of `G5_H0_SIGN_OFF_PACKAGE.md`).
2. Real custodian appointment with name, role, scope and date.
3. H-2a threshold record citing `G5_H2A_THRESHOLD_VALIDATION.json` and the multi-crop procedure.
4. Granted `confirmatory_holdout` authorization record for subject `co3d-holdout`.
5. Custody location and access procedure.
6. Written confirmation that no confirmatory data has been consulted.
7. H-1 reservation, H-2 audit, H-3 seal and H-4 confirmation, all of which wait on items 1–6.
8. D-10 training waits on H-4 plus items 1–6.

No G5 execution; no holdout reserved, audited, sealed or opened; no confirmatory label, mask or
image read; no model trained or calibrated; no threshold, margin, estimand or category set changed;
no ADR-016 edit; no commit. G4 remains **FAIL**, G5 remains **NOT RUN**, U-01 remains **OPEN**,
Wave 4 remains **BLOCKED**, ADR-016 remains **PROPOSED**, and all 16 ambitions remain committed.

---

## 5. Reconciliation addendum — H-0 signature and D-10 approval (2026-11-29)

- H-0 is **signed**: `OWNER-SIGN-OFF-H0-2026-11-29` (FerrariKazu, Owner, 2026-11-29T01:55:00Z),
  root `fab2fa6…c7aad`, ranking `86154c4…91c8a`. The candidate JSON intentionally remains
  `frozen:false` per verifier design; that flag is not proof of an unsigned selection commitment.
  `G5_H0_VERIFICATION.json` status is now `VERIFIED_REPRODUCIBLE_SIGNED`.
- Custodian record corrected: `G5_HOLDOUT_RESERVATION_DRAFT.json` custodian is now
  `agent-supervised-vault`, distinct from owner FerrariKazu. R-04 approver remains FerrariKazu.
- D-10 is **OWNER-APPROVED** for RHAN-ATLAS (recorded in `G5_AUTHORIZATION_REGISTRY.json` as a
  granted `model_training` record, subject `rhan-detection-head`, evidence
  `G5_H0_FREEZE_CANDIDATE.md#OWNER-SIGN-OFF-H0-2026-11-29`). Approved scope: (1) training the
  RHAN detection head on the approved development training split; (2) training the formally selected
  comparator under the approved experimental protocol; (3) post-hoc calibration on validation data
  only; (4) new versioned checkpoints with recorded provenance and SHA-256; (5) preservation of all
  previously frozen checkpoints. Confirmatory holdout must never be used for training, calibration,
  model selection or tuning.
- Training gate remains closed until H-4 confirms the holdout seal; `G5_TRAINING_READINESS.json`
  now reports `h0_signed: true`, `h4_seal_confirmed: false`.

### Updated blockers
1. Real custodian identity already recorded as `agent-supervised-vault` (distinct from owner).
2. H-2a threshold record citing `G5_H2A_THRESHOLD_VALIDATION.json` and the multi-crop procedure.
3. Granted `confirmatory_holdout` authorization is already recorded; custody location and access procedure remain to be filed.
4. Written confirmation that no confirmatory data has been consulted.
5. H-1 reservation, H-2 audit, H-3 seal and H-4 confirmation, all of which wait on items 2–4.
6. D-10 training waits on H-4 plus items 2–4.
