# G5 External Authorization Audit and Request Package (Stage 4)

**Status:** AUDIT COMPLETE — **NO AUTHORIZATION EXISTS FOR G5 ACQUISITION, TRAINING, OR HOLDOUT** ·
**G5 NOT RUN** · **U-01 OPEN** · **Wave 4 BLOCKED** · **ADR-016 PROPOSED** ·
**Date:** 2026-11-27

**Verdict:** every existing instrument in this repository is narrow. Each one authorizes a
specific bounded action and explicitly excludes at least one thing G5 needs. None of them is a
G5 authorization. Stage 4 is therefore complete as an audit and a request package, and Stages 5,
6, 7 (freeze), 8 and 9 remain blocked on the owner and the institution.

This document does **not** grant anything. A manifest is not permission, a licence is not
permission, and an approval for one activity is not approval for another.

---

## 1. What counts as authorization in this project

Six categories are tracked separately, because they are granted by different instruments and one
never implies another:

| Category | What it would authorize | Who can grant it |
|---|---|---|
| `data_use` | Using CO3D v2 (and any second dataset) for the stated research purpose | supervisor / institutional approver |
| `annotation_acquisition` | Downloading annotation or mask archives, and storing them | supervisor + licence review |
| `model_training` | Training or fine-tuning detection heads; fitting calibration | supervisor (scope), compute/storage owner (budget) |
| `confirmatory_holdout` | Constructing, sealing and later accessing a confirmatory holdout | supervisor + custodian |
| `dataset_licensing` | Licence compliance for the dataset (attribution, non-commercial, no redistribution) | dataset licence + project policy |
| `storage` | Approved storage location, retention, and byte budget | supervisor / infrastructure owner |

Decision identifiers follow ADR-016's **owner-level** numbering, not its internal section numbers.
The relevant owner decisions are D-01 (banana admission), D-10 (head-training authorization),
D-11 (uCO3D as a future primary dataset) and D-14 (confirmatory holdout source). Mask acquisition
is required by **approved** decision D-15 (preserve the conservative §3.1 mask-link justification)
but has no owner-level decision identifier of its own; it is tracked as a category and must be
granted before Stage 5 regardless.

A record is valid only if it states: approver name, approver role, UTC date, dataset or model
subject, non-empty scope of permitted activities, restrictions, and an evidence reference.
Publication and upload are **off** unless the record says otherwise. An absent record is a
blocker; there is no default grant and no inference from silence.

Implementation: `rhan_atlas/governance/authorization.py`; tests:
`tests/test_rhan_atlas_governance_authorization.py` (11 passing). Current state file:
`14_VALIDATION/G5_AUTHORIZATION_REGISTRY.json`, which deliberately contains **zero records** —
see §7 for why existing instruments were catalogued rather than transcribed.

---

## 2. Existing instruments, audited

| # | Instrument | Date | What it grants | What it explicitly excludes |
|---|---|---|---|---|
| A | `audit/stage0b_execution_v1/data_use_confirmation.json` | 2026-11-22 | ImageNetV2 matched-frequency validation set: local temperature calibration and one-shot evaluation | publication, upload, redistribution; any dataset other than ImageNetV2 |
| B | `audit/stage0b_execution_v1/execution_approval.json` | 2026-11-22 | protocol `rhan-stage0b-dinov2-b14-temperature/1`, scope `temperature_fitting` + `one_shot_evaluation`, local only | publication, redistribution, any protocol change, any new capability |
| C | `research/stage1c_final_readiness_v1/acquisition_authorization_review.md` | 2026-11-23 | bounded acquisition of the frozen 3,866-member CO3D manifest under a 1.4 GB cap | model training, test evaluation, architecture change, any member outside the manifest |
| D | `research/stage1c_final_evaluation_v1/authorization_receipt.md` | 2026-11-24 | one execution of the locked Stage 1C final evaluation (100 test sequences, 522 images), receipt consumed | any re-run, any training, any additional sequence, any protocol change |
| E | `research/stage1d_m1_final_closure_v2/verbal_approval_record.md` (`S1D-M1-VERBAL-CO3D-2026-11-24`) | 2026-11-24 | institutional/professorial verbal approval for **non-commercial academic research on CO3D v2** as previously described | redistribution, publication, sublicensing, any permission beyond the stated purpose; approver names/titles not supplied |
| F | `research/stage1d_m2_expanded_pilot_execution_v1/pilot_authorization_record.md` | 2026-11-24 | bounded acquisition of 4,000 pilot members, DINOv2 feature extraction, exploratory inference with frozen Stage 1C checkpoints | final Stage 1D training, confirmatory test construction or evaluation, reuse of any Stage 1C source sequence, checkpoint/threshold/architecture changes |
| G | `research/stage1d_m1_final_closure_v2/approval_scope_and_licensing.md` | 2026-11-24 | records the CO3D v2 licence as **CC BY-NC 4.0** after fetching the upstream `LICENSE` on 2026-11-24; keeps institutional approval and licence separate | commercial use, redistribution, derived-artifact redistribution, publication clearance, sublicensing |
| H | `research/stage1d_preregistration_closure_v1/data_use_approval_register.csv` | — | records licence facts per dataset | — (status column for CO3D reads "non-commercial research **pending approval**") |

### 2.1 Finding: instruments E and H contradict each other on CO3D data-use status

E records institutional approval as **CONFIRMED BY USER** (verbal, 2026-11-24). H records CO3D v2
data use as **pending**. Both are in the repository, and neither says it supersedes the other.
Possible explanations are that H was not updated after E, or that E is an attestation without a
written instrument and therefore not treated as approval by the project. The repository does not
resolve it.

This matters beyond bookkeeping. A confirmatory G5 needs **one** coherent authorization basis. If
the owner relies on E, the record must name the approving authority and state the date of approval
and its scope; the current record says the date is "not documented", the names are "not supplied",
and no written instrument exists. Those gaps are recorded, not invented. If the owner relies on H,
data use is pending and D-01 is fully open. **Owner action: reconcile E and H in one record, or
state that H supersedes E.**

### 2.2 Finding: no instrument covers masks

Every instrument above concerns **images** and **features**. CO3D v2 also publishes per-frame
annotations and masks, which are licensed data with their own acquisition path. No record in this
repository authorizes downloading or storing annotation or mask archives for G5. The banana
extraction present locally (`data/co3d/banana_extracted/banana`) contains `frame_annotations.jgz`
and `sequence_annotations.jgz` but **no masks**, and its own `LICENSE`; it is not a G5 supervision
source and carries no G5 authorization.

### 2.3 Finding: no instrument covers model training or holdout construction

C and F both exclude training in writing. F excludes confirmatory test construction and evaluation
in writing. `research/stage1d_m4_dataset_v1/sealed_test_manifest.json` still reads
`{"status": "not_constructed"}`. There is no path in the repository by which G5 heads could be
trained or a confirmatory population constructed today.

### 2.4 Finding: the storage budget is committed elsewhere

Stage 1C holds a 1.4 GB hard cap (used: 1,300,192,975 bytes conservative program total; headroom
≈ 99.8 MB). Stage 1D holds a 7,000,000,000-byte global cap with an audited opening balance of
1,807,476,021 bytes and a 950,000,000-byte M2 sub-budget. No budget line exists for mask archives,
derived-box manifests, head checkpoints, or a sealed holdout, and the Stage 1C headroom is
insufficient for any of them.

---

## 3. Category status

| Category | Status | Basis | Exact gap |
|---|---|---|---|
| `data_use` | **PARTIAL / CONFLICTED** | E (verbal, non-commercial academic research on CO3D v2) vs H (pending) | written, attributed, dated record naming the approving authority; reconciliation with H; explicit statement whether it covers a confirmatory evaluation |
| `annotation_acquisition` | **NOT RECORDED** | no instrument exists; required by approved D-15 | approval to download and store CO3D v2 annotation/mask archives for the frozen subset, with storage location and budget |
| `model_training` | **DENIED** | C and F exclude training in writing | D-10; scope (heads, calibration fitting), compute budget, checkpoint retention, and the rule that frozen Stage 1C checkpoints are not modified |
| `confirmatory_holdout` | **DENIED / NOT RECORDED — RECLASSIFIED 2026-11-28** | F excludes confirmatory construction; sealed manifest `not_constructed`. The institutional-authorization aspect is now treated as covered by the professor permission (instrument E) and is **not** an administrative blocker; the substantive custody controls are tracked separately (`G5_D14_DESIGN_AMENDMENT.md` §D.1) | D-14 amended wording; **custodian named**; access-control procedure; one-shot consumption rule; sealing and access ledger |
| `dataset_licensing` | **RECORDED (licence fact, not permission)** | G: CC BY-NC 4.0, attribution required, no commercial use, no redistribution | confirmation that the research purpose is non-commercial; attribution text for any published table; explicit no-upload policy for derived artifacts |
| `storage` | **PARTIAL, INSUFFICIENT** | Stage 1C 1.4 GB cap (≈99.8 MB free); Stage 1D 7 GB cap | a separate budget and approved location for masks, manifests, checkpoints, and the sealed holdout |

Nothing above is a pass. `data_use` being "partial" does not satisfy D-01, which requires data use,
licensing, and storage together.

---

## 4. Requests to the owner (ready to send, not sent)

Each request is written to be answerable with a yes/no plus the fields the registry needs. Sending
them is the owner's action; this stage does not send, sign, or simulate anything.

### R-01 (maps to D-01) — data use and storage for G5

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

### R-02 (required by approved D-15; no owner-level decision ID) — annotation and mask acquisition

> I request authorization to download CO3D v2 per-frame annotations and masks for a frozen subset
> of development sequences, and to store them locally, in order to derive bounding boxes with a
> frozen mask-to-box rule. The derived boxes will be content-addressed and recorded as
> **derived**, distinct from native annotations. No images or masks will be redistributed.
>
> Please confirm: (1) approval to acquire annotation/mask archives under CC BY-NC 4.0;
> (2) the permitted subset size and byte budget; (3) the approved storage location and retention;
> (4) whether derived boxes may appear in aggregate form in the thesis/paper.

### R-03 (maps to D-10) — model training

> I request authorization to train detection heads and to fit post-hoc calibration on validation
> data only, for the G5-v2 programme. Training would not modify frozen Stage 1C checkpoints, would
> not touch the confirmatory holdout, and would produce artifacts with recorded hashes.
>
> Please confirm: (1) approval to train; (2) permitted compute envelope and wall-clock budget;
> (3) checkpoint retention and storage; (4) that calibration fitting is restricted to validation
> sequences; (5) that no test or holdout data may be used for training or model selection.

### R-04 (maps to D-14) — confirmatory holdout

> **Reclassified 2026-11-28 (proposal, not applied to the request text below).** This request
> conflates an institutional authorization with custody controls. The authorization aspect is
> covered by the professor permission already on record; the custody controls — custodian named,
> access procedure, one-shot rule, deviation policy, sealing, ledger, quarantine checks — are
> genuine prerequisites and are tracked separately. See `G5_D14_DESIGN_AMENDMENT.md` §D.1. The
> original request text is retained unaltered as the historical record.

> I request authorization to construct one sealed, sequence-disjoint, historically unexposed
> confirmatory holdout from an authorized source, with provenance hashes and access control, and to
> open it exactly once after the preregistration artifact is frozen.
>
> Please confirm: (1) the authorized source partitions and the exclusion of all 120 historically
> exposed sequences; (2) who is the custodian and how access is granted and logged; (3) that the
> holdout is single-use; (4) what happens if the first execution fails for infrastructure reasons
> (a recorded deviation, not a silent re-run).

---

## 5. What each decision would unblock

| Decision | Unblocks | Still blocked afterwards |
|---|---|---|
| D-01 | banana admission to the development population (manifest + authorization + training supersession); Stage 7 pilot on permitted development data once R-02 and D-10 exist | training, holdout |
| R-02 (mask acquisition) | Stage 5 acquisition and box derivation; Stage 7 pilot inputs | training, holdout, freeze |
| D-10 | Stage 8 head training and calibration fitting on validation | Stage 9 until the freeze exists |
| D-14 | Stage 6 holdout construction and sealing | Stage 9 until Stages 7–8 are complete |
| D-11 (uCO3D) | nothing in G5-v2; would require its own ADR, ontology version, manifest and vocabulary | all of G5-v2 remains CO3D-only |

No combination of D-01/D-10/D-11/D-14 and R-02 executes G5: D-11 is a future-dataset decision and
does not advance the CO3D path at all. Stage 9 additionally requires the Stage 2
conventions (S-01…S-11) to be recorded as decisions, a frozen preregistration artifact, a frozen
sample size, and frozen model/calibration artifacts.

---

## 6. Authorization validation tooling

`rhan_atlas/governance/authorization.py` provides:

- `AuthorizationRecord` — immutable record; rejects unknown categories, missing approver, role,
  date, scope, or evidence; rejects vague evidence values (`none`, `implied`, `assumed`, `verbal`,
  `tbd`, `unknown`) as evidence references; requires timezone-aware ISO-8601 timestamps.
- `AuthorizationRegistry.category_status()` — `granted` / `denied` / `expired` / `not_recorded`,
  with an injectable `now` for expiry tests.
- `AuthorizationRegistry.covers()` / `has_scope()` — a scope string must name the purpose; a grant
  for `development_manifest` does not cover `confirmatory_holdout`.
- `g5_authorization_report()` — per-decision satisfaction for D-01/D-10/D-11/D-14 with explicit
  blockers, and a top-level `all_satisfied`.
- `load_registry()` / `save_registry()` — canonical round-trip; unknown JSON fields are rejected so
  a typo cannot silently weaken a record.

Tests cover: six categories tracked separately; a granted record requires attribution and evidence;
absence is not approval; one category never satisfies another; all required categories together do
satisfy a decision; expiry; explicit denial; scope naming; publication/upload not implied; round
trip; unknown-field rejection.

**What the tooling intentionally does not do:** it cannot create an approval, cannot infer one from
a licence, a manifest, a README, a verbal attestation, or a previous milestone's scope, and cannot
mark G5 as authorized. It can only record what the owner has written down and compute what remains
blocked.

---

## 7. Why the registry contains zero records today

The existing instruments (A–H) were catalogued rather than transcribed, for three reasons:

1. **Scope mismatch.** None of them covers annotation acquisition, head training, or holdout
   construction. Transcribing them would create records that a downstream tool would read as
   "granted" for categories they do not cover.
2. **Attribution gaps.** E has no approver names or approval date, and states that no written
   instrument exists. A record that satisfies the schema would require inventing those fields.
3. **Contradiction.** H marks CO3D data use as pending while E marks it confirmed. Recording either
   without the owner's reconciliation would choose a side of a conflict this audit is not empowered
   to resolve.

When the owner answers R-01…R-04, each answer becomes one `AuthorizationRecord` in
`G5_AUTHORIZATION_REGISTRY.json`, with the owner's own wording as the evidence reference. Only then
does `g5_authorization_report()` report a decision as satisfied.

---

## 8. Exit criteria for Stage 4

Stage 4 is complete as an audit and request package. It fully closes when:

1. Every one of the six categories has a record with approver, role, date, subject, scope,
   restrictions, and evidence.
2. E and H are reconciled into a single CO3D data-use record.
3. A storage budget exists for masks, manifests, checkpoints and the sealed holdout, distinct from
   the Stage 1C and Stage 1D caps.
4. `g5_authorization_report()` returns `all_satisfied: true` for D-01, D-10, D-11 and D-14, and
   `annotation_acquisition` is `granted` (R-02), which no decision identifier covers.
5. ADR-016 records D-01, D-10, D-11 and D-14 as approved.

Until all five hold, Stages 5, 6, 7 (freeze), 8 and 9 stay blocked, and no acquisition, training,
or holdout access may occur.

---

## Provenance

- Blocker register: `14_VALIDATION/WAVE_03_G5_EXTERNAL_BLOCKERS.md` B-01…B-10.
- ADR: `16_ARCHITECTURE_DECISIONS/ADR_016_G5_SCOPE_RECONCILIATION.md` (PROPOSED).
- Licence baseline: `research/stage1_dataset_gate_v2/DATA_USE_AND_APPROVAL_REQUIREMENTS.md`.
- Stage 1C/1D instruments: paths in §2.
- Exposure figures: `G5_HOLDOUT_EXPOSURE_AUDIT.md`.
- Tooling: `rhan_atlas/governance/authorization.py`; tests 11 passed.
- No authorization granted. No acquisition. No training. No commit. G5 NOT RUN.
