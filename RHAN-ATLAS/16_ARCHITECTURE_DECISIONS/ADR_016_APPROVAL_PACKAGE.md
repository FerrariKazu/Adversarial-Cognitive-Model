# ADR-016 Approval Package — G5-v2 Normative Transition

**Status:** APPROVAL PACKAGE — **ADR-016 REMAINS PROPOSED** · **`g5-eval-v2` REMAINS DRAFT** ·
**NOTHING FROZEN** · **G5 NOT RUN** · **G4 FAIL (unchanged)** · **U-01 OPEN** ·
**Date:** 2026-11-27

This package is what the owner signs to make the G5-v2 evaluation contract normative. It changes no
status, grants no authorization, and freezes nothing. ADR-016 is still **PROPOSED**; the contract is
still **DRAFT**; the evaluator is unchanged.

The Stage 3 instruction was: after the relevant owner decisions are approved, update ADR-016 and make
`g5-eval-v2` normative; otherwise produce the approval package and stop the normative transition.
The four authorization decisions (D-01, D-10, D-11, D-14) are not approved, and the eleven
evaluation-semantics decisions introduced in Stage 2 are not approved. **The normative transition is
therefore stopped at this package.**

---

## 1. Current state

| Item | State |
|---|---|
| ADR-016 | **PROPOSED** — 11 of 15 owner decisions approved on 2026-11-27; 4 pending |
| Approved | D-02, D-03, D-04, D-05, D-06, D-07, D-08, D-09, D-12, D-13, D-15 |
| Pending (authorization) | **D-01** (banana admission), **D-10** (head training), **D-11** (uCO3D future dataset), **D-14** (confirmatory holdout source) |
| Pending (evaluation semantics, new) | **S-01…S-11** — see `14_VALIDATION/G5_V2_EVALUATION_SEMANTICS_DECISIONS.md` |
| `g5-eval-v2` | **DRAFT**; §2.1–2.10 ambiguities unresolved in normative text |
| Normative evaluation code | unchanged; `ap_conventions.py` / `acceptance.py` / `power.py` are non-normative references |
| Margin | M = +0.10 AP50 approved (D-02) but not frozen in a preregistration artifact |
| Sample size | none; power inputs unavailable (no pilot, no masks) |
| G5 | **NOT RUN**; no report exists |
| G4 | **FAIL** — unchanged and out of scope for this package |

---

## 2. Part A — the four pending authorization decisions

These cannot be granted by an ADR. Each needs a recorded institutional/supervisor instrument, and
each has a corresponding request text in `14_VALIDATION/G5_EXTERNAL_AUTHORIZATION_AUDIT.md` §4.

| Decision | Approval wording to record | Required evidence | If approved | If refused or unanswered |
|---|---|---|---|---|
| **D-01** Banana admission | "Banana development sequences are admitted to the G5 population, subject to D-9 conditions 1–3: a verified manifest with content hashes and a sequence-disjoint split, recorded data-use authorization, and supersession of the Stage 1 training gate." | R-01 record with approver, role, date, scope, storage budget; banana manifest hash; training approval (D-10) | banana sequences may be used for development and, if unexposed, for holdout construction; banana test sequences (10/58 frames) remain excluded | G5 population is CO3D apple/bottle/etc. only; banana stays out |
| **D-10** Head-training authorization | "Training of G5 detection heads and fitting of post-hoc calibration on validation data only are authorized, within the stated compute and storage budget, without modifying frozen Stage 1C checkpoints." | R-03 record; compute/storage budget; checkpoint retention policy | Stage 8 may proceed once Stage 5 supervision and Stage 7 freeze exist | no G5 model artifact can be produced; G5 cannot run |
| **D-11** uCO3D as future primary dataset | "uCO3D is accepted as a future option only, requiring its own ADR, ontology version, manifest, class vocabulary and authorization before any acquisition." | licence review (CC BY 4.0 + code licence); separate ADR draft | enables a future programme, not G5-v2 | no effect on G5-v2 (CO3D path) |
| **D-14** Confirmatory holdout source | "The confirmatory holdout may be constructed from [unused banana / unused upstream CO3D / uCO3D], sequence-disjoint from all 120 historically exposed sequences, sealed with provenance hashes and access control, and opened once." | R-04 record naming source partitions, custodian, access procedure, one-shot rule | Stage 6 may construct and seal the holdout; Stage 9 becomes possible | no confirmatory evaluation is possible; G5 stays at exploratory status |

**D-11 deserves emphasis:** it is a *future dataset* decision. Approving it does not advance G5-v2
by one step, and acquiring uCO3D before its own ADR would violate the scope rules. It is listed
because ADR-016 tracks it, not because G5 needs it.

---

## 3. Part B — the eleven evaluation-semantics decisions

ADR-016 states that it "does not introduce additional approval items" beyond D-01…D-15. Recording
S-01…S-11 there would contradict that statement. The proposed vehicle is therefore a **successor
record, `ADR_017_G5_EVALUATION_SEMANTICS.md`**, whose sole function is to record these eleven choices
and point at the normative contract. It does not exist yet; on approval it should be created from
the text in this section. Until then, the choices live only in the Stage 2 decision record, which is
explicitly non-normative.

Proposed ADR-017 front matter:

> **Status:** Proposed — pending owner approval of S-01…S-11
> **Supersedes:** nothing. **Refines:** ADR-016 D-0a and D-2a (evaluation semantics within the
> approved G5-v2 scope). **Does not change:** D-02 margin M = +0.10, G4 status, G5 execution status.

| ID | Ambiguity | Recommendation to record | If the alternative is chosen instead |
|---|---|---|---|
| **S-01** | AP integration convention | All-point (VOC 2010+) interpolation, applied identically to both arms; diagnostics report 11-point and 101-point | 11-point is +0.011 AP50 optimistic on the fixture; comparability to source targets changes |
| **S-02** | Primary AP estimand | Category-balanced macro of per-sequence AP50; per-category and pooled AP reported as diagnostics | pooled vs sequence-mean differ by 0.198 AP50 on the fixture — up to 2× the margin; the gate statistic changes |
| **S-03** | Empty GT / empty population | GT-free sequences excluded and counted (require zero in confirmatory population); empty population is an error, never AP = 0 | vacuous 1.0 credits "no object, no detection"; sign of bias depends on emission behaviour |
| **S-04** | Tie-breaking | Tied-threshold PR curve + canonical-id matching tie-break; requires evaluator change and audit re-run | index tie-break makes AP order-dependent: 0.500 vs 0.250 in a two-GT case |
| **S-05** | Candidate population | All 64 queries per frame, no threshold/NMS, count verified | filtering at 0.5 moves constructed ECE from ≈0.29 to 0.05 by construction — the gate tests the filter |
| **S-06** | Calibration empty-sequence / failure semantics | Failure aborts; no-candidate sequences reported and excluded (require zero); GT-free sequences with candidates count as false positives | "contribute 0" turns a miss into perfect calibration (0.250 → 0.0667 on the fixture); silent skip shrinks the bootstrap denominator |
| **S-07** | ECE acceptance | Point estimate ≤ 0.05 as gate; one-sided 95% upper bound mandatory in the report | bound-as-gate is a deliberate tightening needing its own power endpoint (point 0.044 vs bound > 0.05 case exists) |
| **S-08** | Brier acceptance and sign | Two-sided 95% interval entirely below zero; Δ = Brier_RHAN − Brier_prior; same population and pairing | one-sided is a relaxation of the written contract; requires explicit approval |
| **S-09** | AP50 interpretation | Rule A: `LCB95(Δ) > M` | Rule B (`Δ̂ ≥ M` and `LCB > 0`) disagrees on marginal results and cuts the required n from 56 to ≈18 in the illustrative design |
| **S-10** | Sample size and power inputs | Do not freeze n; pilot to estimate sd of paired per-sequence ΔAP50, then freeze the calculation | any fixed n without pilot inputs is unverifiable; the Forge ≈1,300 figure is REPORTED/UNVERIFIED and not adoptable |
| **S-11** | Frame identity | Require non-null `frame_id`; raise when missing | pooling by sequence permits cross-frame matching and silent false true positives |

Detailed alternatives, consequences, measurements and required tests are in
`14_VALIDATION/G5_V2_EVALUATION_SEMANTICS_DECISIONS.md` §1–§11. Each S-decision is a single
yes/alternative choice; none of them changes M, the G4 outcome, or the G5 execution status.

### 3.1 Interaction the owner should decide knowingly

S-02 and S-09 jointly determine the gate statistic and the sample size. Choosing the category-balanced
estimand (S-02 recommendation) while keeping rule A (S-09 recommendation) gives the most conservative
combination and the largest required n. Choosing pooled AP (S-02 alternative 1) with rule B would be
materially easier to pass and would not test the same claim. Any mixed choice must be written down
explicitly, because the report will be read as if the recommended combination were in force.

---

## 4. Part C — exact normative transition procedure

Only after Part A and Part B are recorded. Each step names who acts and what must be true to proceed.

| # | Step | Actor | Abort condition |
|---|---|---|---|
| 1 | Record signatures in §5 of this package (one row per decision, chosen option, approver, UTC date) | owner | any decision left blank |
| 2 | Create `ADR_017_G5_EVALUATION_SEMANTICS.md` with status **ACCEPTED** for S-01…S-11 and the recorded dates | agent, on owner instruction | any S decision signed as "alternative" without the alternative named |
| 3 | Update ADR-016 status lines for D-01, D-10, D-11, D-14 only; keep D-02…D-15 text unchanged | agent, on owner instruction | any approved decision's text is edited |
| 4 | Promote `WAVE_03_G5_V2_EVALUATION.md` header from DRAFT to **NORMATIVE v1.0.0**, inline the chosen conventions, record the file hash | agent | contract still contains an unresolved convention |
| 5 | Implement S-04 and S-11 evaluator changes; re-run the 33 independent audit tests plus the evaluation suite; record before/after behaviour | agent | any previously passing evaluator test fails for a reason other than the intended change |
| 6 | Update the preregistration template to require the chosen conventions, M, the acceptance rule, and either a frozen n or an explicit `sample_size: unresolved` with reason | agent | template permits a frozen record with unresolved n |
| 7 | Update `ACCEPTANCE_MATRIX.md` and `VERIFICATION_LOG.md`; regenerate and verify `MANIFEST.sha256` | agent | manifest mismatch introduced by this transition |

**What the transition does not do:** it does not run G5, does not create a holdout, does not train a
model, does not freeze a sample size, does not change G4, and does not close U-01. A normative
contract with no data, no model, and no frozen n is still not an evaluation.

---

## 5. Part D — prohibitions during the transition

1. **Do not mark ADR-016 ACCEPTED.** Its own rule keeps it Proposed until the supervisor/
   institutional decisions exist; only the four pending rows may change.
2. **Do not edit approved decision text.** D-02's M = +0.10, D-03's dropped mask IoU threshold,
   D-15's conservative mask-link rule and the rest are fixed. A change requires a new decision ID.
3. **Do not relax a requirement to match a measured result.** S-07/S-08/S-09 alternatives are
   available as *decisions*, never as post-hoc rescues after seeing holdout numbers.
4. **Do not apply new conventions retroactively.** Any change to tie-breaking or estimation applies
   to the frozen v2 contract; historical Stage 1B/1C/G4 results keep their original definitions and
   their original verdicts.
5. **Do not record an approval that is not written down.** A verbal statement must be transcribed
   with approver, role and date by the owner before it can satisfy a record; the registry rejects
   vague evidence by construction.
6. **Do not freeze a sample size without power inputs.** `unresolved` is the honest state.
7. **Do not describe synthetic or exploratory numbers as G5 evidence.** The Stage 2 measurements are
   evaluator-sensitivity illustrations only.

---

## 6. Part E — signature block (to be completed by the owner)

Nothing below is pre-filled. A blank row is a pending decision, not a default.

### 6.1 Authorization decisions

| Decision | Approved (Y/N) | Chosen scope / source | Approver name | Role | UTC date | Evidence reference |
|---|---|---|---|---|---|---|
| D-01 Banana admission | | | | | | |
| D-10 Head training | | | | | | |
| D-11 uCO3D future dataset | | | | | | |
| D-14 Holdout source | | | | | | |

### 6.2 Evaluation-semantics decisions

| Decision | Recommendation | Chosen option (recommended / alternative, specify) | Approver | UTC date |
|---|---|---|---|---|
| S-01 AP integration | all-point | | | |
| S-02 AP estimand | category-balanced sequence mean | | | |
| S-03 Empty GT | exclude, require zero | | | |
| S-04 Tie-breaking | tied-threshold + canonical id | | | |
| S-05 Candidate population | all 64 queries | | | |
| S-06 Calibration empty/failure | abort / report / exclude | | | |
| S-07 ECE acceptance | point gate + bound reported | | | |
| S-08 Brier acceptance | two-sided, Δ = RHAN − prior | | | |
| S-09 AP50 interpretation | rule A (`LCB > M`) | | | |
| S-10 Sample size | do not freeze; pilot first | | | |
| S-11 Frame identity | require `frame_id` | | | |

---

## 7. Exit criteria for Stage 3

Stage 3 is **stopped** (not complete in the normative sense). It completes only when:

1. All four Part A decisions have recorded authorization evidence, and
   `g5_authorization_report()` reports `all_satisfied: true`.
2. All eleven Part B decisions are recorded in an accepted ADR-017.
3. Steps 4–7 of Part C have been executed and verified, with the manifest regenerated.
4. ADR-016's four pending rows are updated, with no other text changed.
5. `g5-eval-v2` carries a NORMATIVE version and a recorded hash, and no unresolved convention.

Until then: ADR-016 PROPOSED, `g5-eval-v2` DRAFT, nothing frozen, G5 NOT RUN, G4 FAIL unchanged.

---

## Provenance

- `16_ARCHITECTURE_DECISIONS/ADR_016_G5_SCOPE_RECONCILIATION.md` (PROPOSED; cross-reference table
  and review sections).
- `14_VALIDATION/WAVE_03_G5_V2_EVALUATION.md` (DRAFT contract).
- `14_VALIDATION/WAVE_03_G5_V2_INDEPENDENT_AUDIT.md` (audit findings driving S-01…S-11).
- `14_VALIDATION/G5_V2_EVALUATION_SEMANTICS_DECISIONS.md` (Stage 2 detail and measurements).
- `14_VALIDATION/G5_EXTERNAL_AUTHORIZATION_AUDIT.md` (Stage 4 evidence and request texts).
- No commit. No status changed by this package.
