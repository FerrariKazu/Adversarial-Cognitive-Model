# G5 Critical Path Reconciliation

**Status:** **RECONCILED PLAN — G5 NOT RUN** · **NOTHING FROZEN** · **NO AUTHORIZATION GRANTED** ·
**ADR-016 PROPOSED** · **`g5-eval-v2` DRAFT** · **G4 FAIL (unchanged)** · **U-01 OPEN** ·
**Wave 4 BLOCKED** · **All 16 ambitions remain committed**
**Date:** 2026-11-27
**Supersedes:** the execution order in `G5_STAGES_02_09_EXECUTION_REPORT.md` §6 (the report's stage
statuses remain accurate; its ordering does not).

> **Addendum 2026-11-28:** §14 states the exact G4 → G5 dependency from the roadmap and acceptance
> sources, distinguishing execution from claim. §15 records the D-14 design amendment, the R-04
> reclassification (institutional authorization removed as a blocker; custody controls kept as
> named prerequisites) and the revised dependency sequence.
>
> **Addendum 2026-11-29: OD-D14-1 … OD-D14-6 are OWNER-APPROVED**, together with the R-04
> reclassification and the G4/G5 wording correction. §15's "proposed" wording is preserved as
> history; see §16 for the approved state. **H-0 is not frozen**, no custodian is named, and no
> reservation, sealing or opening is authorised. No gate status changed.

This document reconciles the Stages 2–9 findings into one route to G5. It changes no status, grants
nothing, acquires nothing and trains nothing. Where it disagrees with the earlier report, the earlier
order is wrong and is corrected here.

---

## 1. Three findings that move the path

| # | Finding | Effect on the order |
|---|---|---|
| F1 | All **1,019** exposed CO3D sequences are DESIGN/EXPLORATORY; 0 confirmatory-eligible; the exposure includes a Stage 1B train/validation duplicate pair | no local sequence can be the holdout; D-14 must name an external source (see §6) |
| F2 | `12_104_640` was excluded from Stage 1C and then used in the Stage 1D pilot; no exception exists; the quarantine did not propagate | every future manifest needs a quarantine check; Stage 1B validation evidence is restricted |
| F3 | The Stage 1D pilot produced 12,000 **classification** predictions, no boxes, no AP50 | the power pilot cannot run before a trained detector exists; **D-10 precedes the pilot**, not the reverse |

The earlier report ordered *pilot → n → D-10 → holdout*. F3 makes the pilot impossible at that
point, and F1 makes a holdout decision after development outcomes both unsafe and unavailable. The
revised order below puts **D-14 reservation and sealing before training**, and **training before the
pilot**.

## 2. Owner decisions still pending

| ID | Decision | Current state | Blocks |
|---|---|---|---|
| D-01 | banana admission to the development population | PENDING | an 11-category estimand; nothing else |
| D-10 | head training / calibration fitting | **OWNER-APPROVED (scope) 2026-11-29** — training and calibration still gated on H-4 sealing and the operational `model_training` record | Stage 8, the pilot, the freeze, Stage 9 |
| D-11 | uCO3D as a future dataset | PENDING | the D-14 fallback only |
| D-14 | confirmatory holdout source | PENDING, **wording must be amended** (§6) | reservation, sealing, training, Stage 9 |
| S-01…S-11 | evaluation semantics, **especially S-02 (estimand and aggregation)** | PENDING | the frozen preregistration, n, the gate itself |

A decision is not a record. Each becomes effective only when an `AuthorizationRecord` exists in
`G5_AUTHORIZATION_REGISTRY.json` with approver, role, date, scope and non-placeholder evidence.

## 3. Authorization requests and records

| Request | Grants | State | Required before |
|---|---|---|---|
| R-01 (→ D-01) | `data_use` + `storage`: CO3D development use, confirmatory evaluation, storage location and byte budget, retention | **REQUEST — NOT GRANTED** (register: `pending`; verbal record insufficient — see `G5_DATA_USE_CONFLICT_ADJUDICATION.md`) | Stage 5 acquisition, training, holdout construction, publication |
| R-02 | `annotation_acquisition`: CO3D masks/annotations for a frozen development subset | **REQUEST — NOT GRANTED** | supervision, training, pilot |
| R-03 (→ D-10) | `model_training`: heads + calibration on validation only | **OWNER-APPROVED SCOPE 2026-11-29**; operational registry record and compute envelope still absent; training gated on H-4 | training, pilot |
| R-04 (→ D-14) | `confirmatory_holdout`: reserve, audit, seal, one opening | **RECLASSIFIED (2026-11-28)** — institutional authorization aspect covered by the professor permission; substantive custody/integrity controls (custodian, sealing, access ledger, one-shot opening, quarantine checks) remain as named prerequisites, not as an administrative blocker | reservation, sealing, Stage 9 |
| D-11 / new ADR | uCO3D use | **NOT REQUESTED** | fallback path only |

**Addendum 2026-11-29 (R-01/R-02/R-03 classification).** R-01, R-02 and R-03 are **not** blocked by
redundant institutional paperwork: the professor permission covers the institutional-authorization
aspect for all three, the same way it covers R-04. What remains as genuine prerequisites are the
substantive requirements already named in each row — licensing/data-use terms, annotation
acquisition, storage and byte budget, retention, compute, custody — not a separate approval chain.
R-04 keeps its custody controls (custodian, sealing, access ledger, one-shot opening, quarantine
checks) as named prerequisites. D-11 stays conditional on switching to uCO3D and is not requested
otherwise. G5 execution remains independent of G4; only the claim of a G5 PASS depends on G4.

The data-use conflict is **not resolved** by this document: the authoritative register says
`pending`, the verbal record has no approver identity or instrument, and the project validator
rejects `verbal` as an evidence reference. G5 stays fail-closed on `data_use`.

## 4. Exposure restrictions (binding on every later step)

Machine-readable: `G5_SEQUENCE_EXPOSURE_CLASSIFICATION.json` (1,019 sequences, 0 eligible, root
`27952056…`) and `G5_QUARANTINE_REGISTRY.json` (root `2f23afcf…`).

| Restriction | Consequence |
|---|---|
| 1,019 sequences = DESIGN/EXPLORATORY | usable for development only; **never** for confirmation |
| `12_104_640`, `120_14058_28338` quarantined | excluded from every manifest; `require_clear` fails closed |
| Stage 1B validation contains a near-duplicate of its own training data | Stage 1B validation numbers are contaminated; not usable for selection, calibration or pilot |
| Stage 1D pilot used a Stage 1C-excluded sequence | the pilot's rows for `12_104_640` are flagged, historical artifacts preserved unchanged |
| No annotation was acquired for any partition | there is no box/mask supervision anywhere in the repository today |

**Development-data requirement.** After R-02, supervision must be built from the 1,017
non-quarantined exposed sequences, split sequence-disjointly into **train / calibration / pilot**
(no sequence in two roles). The 120 official test-split sequences may be development training data,
but they were previously used to report the Stage 1C locked-test result and must be labelled as
such in any later document. No development split may draw on the sealed holdout.

## 5. Pilot and training order (F3)

**The power pilot requires trained heads. There is no permitted route to it without D-10.**

Why: the quantity needed is the variance of the paired per-sequence ΔAP50 between candidate and
comparator. AP50 needs boxes and ground-truth boxes. Today there are neither mask-derived GT boxes
(no R-02) nor a detection head emitting boxes (no D-10). The Stage 1D pilot's 12,000 rows are
10-way classification decisions from frozen Stage 1C checkpoints; they contain no boxes, no IoU and
no AP. They cannot estimate σ(ΔAP50) under any transformation.

What the existing pilot *can* support, and only this:

- per-sequence difficulty and frame-count variation (descriptive);
- a smoke test of the analysis pipeline (manifest → per-sequence values → paired differences);
- a prior for the *sign* and rough magnitude of per-sequence disagreement, not for AP50 variance.

**Option A (recommended): D-10 → train → pilot → n.** Train candidate and comparator, run both on
frozen **development** pilot sequences not used in training, compute paired per-sequence ΔAP50,
estimate σ, then `margin_based_sample_size(expected_effect, margin=0.10, sd=σ)` from
`rhan_atlas/evaluation/power.py`.

**Option B (if the owner declines a pilot): fixed-pool design with a reported MDE.** Freeze n at the
sealed pool capacity and report the minimum detectable effect instead of claiming power. Planning
arithmetic under the frozen normal approximation, one-sided α = 0.05, power 0.80, margin 0.10:

| n sequences | MDE above margin, σ = 0.20 | σ = 0.30 |
|---:|---:|---:|
| 100 | 0.050 | 0.075 |
| 200 | 0.035 | 0.053 |
| 316 (full CO3D test pool, §6) | 0.028 | 0.042 |

So a full-pool design can only detect a true effect of roughly **0.14 or larger** if σ ≈ 0.30. If the
effect is smaller, the study reports a null — it does not report a trend. These are planning
numbers, not evidence.

**Prohibited shortcut:** running an "exploratory" pilot on sealed-holdout data to obtain σ. That
consumes the one-shot holdout and converts the confirmatory test into a development exercise.

## 6. Confirmatory source (D-14)

Full assessment: `G5_D14_SOURCE_INDEPENDENCE_ASSESSMENT.md`.

- **Primary:** fresh upstream CO3D v2 **test-split** sequences not among the 1,019. Recorded
  availability: 436 test-split sequences across the ten categories, 120 already exposed, **316
  free**, before near-duplicate exclusions. Binding categories: bowl 10 free, donut 18.
- **Fallback:** uCO3D (CC BY 4.0, 170k videos, 1,070 LVIS categories) — only under D-11, a new ADR,
  a licence record and its own audit. A separate release is **not** evidence of independent
  observations.
- **Rejected:** local sequences (all exposed), unused local banana (none — 100 exposed), MVImgNet
  (domain and access terms), synthetic data (not observations).
- **Mandatory:** image-level near-duplicate audit of every candidate against all 1,019 exposed
  sequences, because CO3D has no object identity and cross-sequence same-object captures are proven.
  The audit may only remove sequences; it can never add or reorder them.
- **Decision point:** if the audited pool has fewer than 10 sequences in any category, D-14 is
  reopened **before training**, with uCO3D as the candidate.

### D-14 wording amendment required

> No locally acquired CO3D sequence is confirmatory-eligible. The holdout is drawn from fresh
> upstream CO3D v2 test-split sequences not among the 1,019 exposed sequences, reserved by a frozen
> canonical rule and sealed by a named custodian **before G5 training begins**. uCO3D is authorised
> only as a fallback under a separate ADR and licence record, after its own near-duplicate audit.

## 7. Holdout sealing and access sequence

| Gate | Action | Who | Precondition |
|---|---|---|---|
| H-0 | freeze the reservation rule (category-stratified, canonical-ID order, seal the whole surviving pool; evaluation set = first *n*) | owner, in preregistration | S-02 recorded; D-14 amended |
| H-1 | reserve by ID from upstream metadata only (no images, no labels) | **named custodian** | H-0; **custodian appointed** (replaces "R-04 granted" — see §15.2) |
| H-2 | near-duplicate audit against the 1,019 (hash + embedding, frozen thresholds); only per-sequence verdicts leave the custodian | custodian | H-1 |
| H-3 | seal: content-addressed manifest, append-only access ledger, labels held by custodian | custodian | H-2 |
| H-4 | custody receipt: pool hash, category counts, audit verdict, `require_clear` pass | custodian + owner | H-3 |
| H-5 | training completes without any holdout access | — | H-4, D-10 |
| H-6 | pilot completes on development data only | — | H-5 |
| H-7 | preregistration frozen (n or MDE, estimand, margin, model hashes) | owner | H-6 |
| H-8 | **one** opening, logged, executed once | custodian | H-7 |
| H-9 | evaluation run once under the frozen plan; deviations recorded, never silently re-run | evaluator | H-8 |

Any access before H-8 other than H-1…H-4 is a protocol violation, recorded as such.

## 8. Preregistration dependencies

The freeze requires, at minimum:

1. S-01…S-11 recorded as decisions, including the primary estimand
   (`category_balanced_sequence_ap50`) and the statement that pooled AP is not the gate statistic.
2. Margin frozen at +0.10 (D-02) as a constant in the artifact.
3. n (Option A) or MDE with fixed n (Option B), with the power model version
   (`g5-paired-normal-approx-v1`) and every input value recorded.
4. The dev split manifest, supervision manifest and calibration manifest, content-addressed.
5. Candidate and comparator checkpoint hashes; the calibration fit's data scope (validation only).
6. Holdout custody receipt (H-4) and the reservation rule (H-0).
7. The evaluator version and its hash; AP convention (all-point, `tie_mode="group"`).
8. Exclusion rules (quarantine, GT-free sequences, GT-free categories) and the one-shot deviation
   policy.
9. The exact G5 report schema (primary, per-category, per-sequence distribution, diagnostics,
   deviations).

Nothing may change after the freeze except through a recorded, pre-specified deviation rule.

## 9. Training dependencies

D-10 (R-03) **and** R-02 masks **and** R-01 storage **and** H-4 sealing, plus:

- frozen dev split with no sequence overlap between train / calibration / pilot;
- quarantine check on every manifest build (`QuarantineRegistry.require_clear`);
- no holdout access, no test-split data for training or selection;
- calibration fitted on the calibration split only, frozen and hashed;
- checkpoints hashed and recorded; compute and wall-clock envelope within the approved budget;
- the comparator trained and frozen under the same protocol, so the paired comparison is fair.

## 10. Exact G5 entry and exit conditions

**Entry (all required, none substitutable):**

1. ADR-016 approved, with D-01/D-10/D-11/D-14 in their amended wording.
2. S-01…S-11 recorded.
3. R-01, R-02 and R-03 granted and recorded with evidence, approver, role, date, scope. R-04's
   institutional-authorization aspect is covered by the professor permission and is **not** an
   entry requirement; its substantive custody and integrity controls are entry items 5 and 6
   (custodian named, sealed holdout, custody receipt, quarantine check) — see §15.2.
4. Development supervision and split manifests frozen (`annotation_acquisition` complete).
5. Sealed holdout with custody receipt H-4 and a passed quarantine check.
6. Candidate and comparator trained, calibrated, frozen and hashed.
7. Power pilot complete and n recorded — or Option B MDE recorded.
8. Preregistration artifact frozen, including evaluator hash.
9. `G5 STATUS: NOT RUN` until H-8; the evaluation is executed once, under the frozen artifact.

**Exit (G5 complete):**

1. One logged opening and exactly one evaluation execution under the frozen plan.
2. Report contains the primary estimand with its paired interval, per-category AP50, the per-sequence
   distribution, and pooled/frame/sequence-mean diagnostics.
3. The verdict is stated as PASS/FAIL by the frozen rule (`Δprimary > 0.10`), with no reinterpretation
   after seeing the numbers.
4. Every deviation (infrastructure, data, code) is recorded with its effect on the result.
5. All artifacts hashed; the access ledger closed; the holdout marked consumed.
6. G5 status updated by the owner. **G4 remains FAIL, U-01 remains OPEN, Wave 4 remains BLOCKED**
   unless the owner separately changes them.

## 11. Revised unblocking sequence

| Step | Work | Gate | Owner input |
|---|---|---|---|
| 0 | reconciliation (this document, classification, registry, four supporting reports) | done | none |
| 1 | data-use and storage record | R-01 → D-01 record | written, attributed |
| 2 | evaluation semantics recorded | S-01…S-11 | approval |
| 3 | mask acquisition and supervision build | R-02 | approval + budget |
| 4 | D-14 amendment | D-14 | approval |
| 5 | reserve + audit + seal holdout (custodian, sealing, access ledger, one-shot rule) | H-0…H-4 | custodian named |
| 6 | train candidate + comparator, freeze calibration | D-10, R-03, H-5 | approval + compute |
| 7 | power pilot on development data → n (or Option B MDE) | H-6 | none beyond 1–6 |
| 8 | freeze preregistration | H-7 | signature |
| 9 | execute G5 once | H-8, H-9 | custodian opens |

Steps 3–5 are concurrent-eligible; **5 must finish before 6**, and 6 must finish before 7.

> **Superseded in part (2026-11-28):** §15 replaces step 4 with two steps (D-14 amendment
> approval, then frame-floor/H-0 freeze), reclassifies R-04, and states that G4 FAIL is not a
> G5 execution blocker. The numbering below is retained as the original record.

## 12. What changed from the earlier report, explicitly

| Earlier report | Reconciliation | Reason |
|---|---|---|
| pilot before D-10 | **D-10 and training before pilot** | F3: no boxes, no AP50, no σ |
| D-14 after Stage 8 | **D-14 amendment + reservation + sealing before training** | holdout must be chosen before outcomes can influence it |
| holdout may use local sequences | **no local sequence eligible** | F1: all 1,019 exposed |
| quarantine treated as a Stage 1C matter | **programme-level registry + fail-closed check** | F2 |
| data-use conflict noted | **fail-closed adjudication; register governs** | §3 |
| aggregation recommendation | **primary estimand fixed in wording; not frozen** | §8 |

## 13. Not done

No data acquired, no model trained, no holdout constructed, reserved or opened, no label read, no
threshold changed, no historical record edited, no commit made. G5 remains NOT RUN. The only new
artifacts are analysis: a classification, a registry, two modules, two test files and five documents.

---

## 14. Exact G4 → G5 dependency (addendum, 2026-11-28)

This section answers one question precisely, because the gate numbering invites the wrong
answer: **G5 is not downstream of G4's evidence.** The dependency is real but indirect, and it
has two halves that must not be conflated.

### 14.1 What each source actually says

| Source | Text | What it establishes |
|---|---|---|
| `15_IMPLEMENTATION_ROADMAP/WAVE_03_PERCEPTION.md:19` | "Wave 1 contracts; Wave 2 interfaces (no filter dependency)." | Wave 3's declared input from Wave 2 is the **interface**, explicitly not the filter |
| `15_IMPLEMENTATION_ROADMAP/MASTER_ROADMAP.md:12` | Wave 2 row, exit gate "G2/G3/G4" | G4 is Wave 2's exit gate, not a Wave 3 entry gate |
| `14_VALIDATION/ACCEPTANCE_MATRIX.md:8` | "Gates are cumulative. A later gate cannot be claimed if an earlier one fails." | the *claim* rule — this is where G4 reaches G5 |
| `15_IMPLEMENTATION_ROADMAP/WAVE_04_EVIDENCE_AND_BELIEF.md` (via `WAVE_04_READINESS_ASSESSMENT.md:59`) | Wave 4 entry requires "G3, G4, G5" with G0–G2 already passing | both gates are prerequisites of the next wave, independently |
| This document, §10 exit item 6 | "G4 remains FAIL, U-01 remains OPEN, Wave 4 remains BLOCKED unless the owner separately changes them." | completing G5 does not touch G4 |

### 14.2 The two halves

1. **Execution dependency: none.** No G5 entry condition in §10 names G4. The G5 evaluator, the
   holdout path, and the confirmatory run consume images, boxes, masks and a trained detection
   head. None of them consumes the FL-RBPF posterior, and G4's evidence — synthetic per-detection
   KL against an exact enumeration oracle — is not an input to AP50. G5 can therefore be
   prepared and, once its own nine entry conditions are met, executed while G4 is FAIL.
2. **Claim dependency: total.** By the cumulative rule, a G5 PASS cannot be claimed as gate
   progress while G4 fails. Operationally, G5 may reach a verdict, but the programme cannot
   record "G5 PASS" as an advance, cannot use it to justify Wave 4, and cannot cite it as
   evidence that the perception layer is validated end-to-end.

### 14.3 What follows, stated plainly

- **G5 work is not wasted by G4 FAIL**, and G5 cannot repair G4: the two gates measure different
  observables, so a G5 PASS is not evidence for G4 and a G4 re-run is not evidence for G5.
- **Neither gate substitutes for the other.** Wave 4 needs G3, G4 and G5 recorded PASS
  separately; G5 alone does not open it.
- **Ordering in practice:** G4's remediation (proposal-contract ADR + `IMPORTANCE_WEIGHTING.md`
  amendment, per `ARCHITECTURAL_INCONSISTENCY_REGISTER.md` AI-021) is independent of G5's
  blocker chain (R-01…R-04, D-10, D-14, H-0…H-9). They can proceed concurrently; the owner is
  the only place they meet.
- **Status today:** G4 **FAIL** (measured), G5 **NOT RUN**. Nothing in this addendum changes
  either.

---

## 15. D-14 design amendment and R-04 reclassification (addendum, 2026-11-28)

Proposed text and the full analysis: `G5_D14_DESIGN_AMENDMENT.md` (**DRAFT, NOT
OWNER-APPROVED**). This section records only what changes in *this* document's ordering.
Nothing here is approved, nothing is frozen, and no gate status moves.

### 15.1 D-14 amendment — six proposed owner decisions

| ID | Proposed decision | Consequence |
|---|---|---|
| OD-D14-1 | Primary eligibility floor = ≥ 3 protocol-listed frames | full free pool (316) eligible by metadata; bowl 10 with zero audit margin |
| OD-D14-2 | Pre-declared sensitivity population = ≥ 6 protocol-listed frames | 194 sequences; bowl 9, so the sensitivity analysis cannot reach 10 in bowl |
| OD-D14-3 | Exclude the ten `manyview_test_0` sequences; keep them as a documented reserve | pool stays 316; admission needs a recorded protocol-mixing decision, not a capacity top-up |
| OD-D14-4 | Retain all ten categories | bowl's 10 remains the binding constraint; dropping a category would change S-02 |
| OD-D14-5 | Reopen n = 100–200 / 10–20 per category; allow unequal per-category counts constrained by post-audit capacity, all-ten representation, development-only paired σ, and prospective power under S-02/S-09 Rule A | n becomes a per-category vector, not a round total |
| OD-D14-6 | Explicit stop condition if capacity cannot reach the preregistered power: report the achievable MDE or obtain a separately authorised source; no margin reduction, no α change, no category drop, no many-view admission | the study may legitimately end with an MDE report rather than a power claim |

`G5_HOLDOUT_RESERVATION_DRAFT.md` §6 rule 2 keeps its `any`/`six_frame`/`eight_frame` options
until the owner approves OD-D14-1/2; the pool artifact (`G5_HOLDOUT_POOL_DRAFT.json`, root
`f6dd96af…4a8580`) is metadata-only and does not change.

### 15.2 R-04 — reclassified, custody controls identified separately

R-04 bundles two different things, and only one of them is paperwork:

| Component of R-04 | Classification | Effect here |
|---|---|---|
| Permission to use CO3D data for a confirmatory evaluation | institutional authorization | **not a blocker** — covered by the previously established professor permission for non-commercial academic research on CO3D v2 |
| Custodian named, access procedure, one-shot rule, deviation policy, sealing protocol, append-only access ledger, content-addressed manifest, quarantine checks | substantive custody / integrity control | **retained as named prerequisites** (H-1…H-4 and the sealing step), not as an administrative approval |

So R-04 no longer appears as an approval gate in §3 or §10 item 3. What replaces it is the
custody chain that already exists in §7: H-1 reserve, H-2 audit, H-3 seal, H-4 custody receipt,
plus a **named custodian**, which is still absent and still blocks H-1. Removing the
administrative framing does not shorten the work; it stops an already-permitted activity from
being reported as unauthorized.

### 15.3 Revised dependency sequence

| Step | Work | Gate | Owner input | Replaces |
|---|---|---|---|---|
| 0 | reconciliation, S-01…S-11 recorded, R-01…R-03 accepted at owner level | done | — | §11 steps 0, 2 |
| 1 | data-use and storage record transcribed (R-01) | R-01 → D-01 record | written, attributed | §11 step 1 |
| 2 | mask acquisition and supervision build | R-02 | approval + budget | §11 step 3 |
| 3 | **D-14 design amendment approved** (OD-D14-1…6) | D-14 | approval | §11 step 4 |
| 4 | **Frame floor frozen (H-0)**, many-view reserve recorded | H-0 | signature | new |
| 5 | reserve + audit + seal; **custodian named**; H-1…H-4 | custody chain | custodian | §11 step 5 |
| 6 | train candidate + comparator, freeze calibration | D-10, R-03, H-5 | approval + compute | §11 step 6 |
| 7 | power pilot → per-category n or Option B MDE | H-6 | none beyond 1–6 | §11 step 7 |
| 8 | freeze preregistration | H-7 | signature | §11 step 8 |
| 9 | execute G5 once (G4 FAIL does not block execution; it blocks the claim) | H-8, H-9 | custodian opens | §11 step 9 |

Steps 2–5 are concurrent-eligible; **5 must finish before 6**, and 6 before 7. Step 3 must
precede step 4, because H-0 cannot encode an unapproved floor.
