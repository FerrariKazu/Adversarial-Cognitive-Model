# G5 Preregistration and Power — Status (Stage 7)

**Status:** preregistration **INFRASTRUCTURE COMPLETE** · artifact **NOT FROZEN** · sample size
**UNRESOLVED** · power work **PARTIAL** (arithmetic only; no permitted data to estimate inputs) ·
**G5 NOT RUN** · **Date:** 2026-11-27

**Headline:** the freeze mechanism now cannot accept an incomplete plan, and the draft artifact is
explicitly unfrozen with `sample_size: null`. The sample size is not estimated because the inputs
cannot be estimated: there is no mask supervision and no authorized training, so no pilot can
produce the standard deviation of paired per-sequence ΔAP50. Freezing n now would be fabrication.

---

## 1. What changed

| Item | Before | Now |
|---|---|---|
| Preregistration record | legacy `g5-preregistration-v1`; freeze required margin, sample-size *inputs*, holdout name, comparator code hash, artifact hashes | `G5V2PreregistrationRecord`: additionally requires nine explicit convention choices, a sample-size status, a complete statistical analysis plan, metric definitions, model identity and dataset identity |
| Convention ambiguity | unresolved in the DRAFT contract | cannot be frozen without naming a choice for each of S-01…S-11's fields |
| Sample size | optional `None` with no status | `resolved` requires a positive integer and a power-model version; `unresolved` requires a recorded reason and forbids a number |
| Modification after freeze | field assignment rejected | unchanged, plus `verify_unchanged(expected_sha256)` and a recorded `frozen_at_utc` |
| Artifact | none | `G5_PREREGISTRATION_DRAFT.json` (unfrozen) and `G5_POWER_INPUTS_SKELETON.json` (no values) |

Legacy records remain valid; the v2 class is a subclass, so existing behavior is not silently
changed and `version` is checked.

---

## 2. What a frozen v2 record must contain

Validation (`G5V2PreregistrationRecord.validate(require_frozen=True)`) rejects the record unless all
of the following hold. Allowed values are enumerated, so a placeholder, a vague qualifier, or a blank string cannot
pass.

| Field | Allowed values / requirement |
|---|---|
| `ap_integration` | `all_point`, `eleven_point`, `hundred_point` |
| `ap_estimand` | `category_balanced_sequence_mean`, `sequence_mean`, `pooled_category_macro`, `micro` |
| `empty_gt_policy` | `exclude`, `zero`, `vacuous_one` |
| `tie_breaking` | `tied_group_canonical_id`, `index_order` |
| `candidate_population` | `all_queries`, `top_k`, `thresholded` |
| `calibration_empty_sequence_policy` | `abort_on_failure_exclude_empty`, `skip`, `zero`, `undefined` |
| `ece_acceptance` | `point`, `upper_bound`, `point_and_upper_bound` |
| `brier_acceptance` | `two_sided`, `one_sided`, `point` |
| `ap50_acceptance_rule` | `lcb_greater_than_margin`, `point_ge_margin_and_lcb_greater_than_zero` |
| `sample_size_status` | `resolved` or `unresolved` |
| `sample_size` | positive integer iff resolved; must be `None` iff unresolved |
| `sample_size_unresolved_reason` | non-empty iff unresolved |
| `power_model_version` | non-empty iff resolved |
| `analysis_plan` | every key of `ANALYSIS_PLAN_KEYS` present and non-null: endpoint, alpha, power, sidedness, test procedure, clustering adjustment, exclusion rate, design effect, prior-estimation population hash |
| `metric_definitions` | non-empty map, e.g. `ap50`, `ece`, `brier` |
| `model_identity` | non-empty map (candidate and comparator) |
| `dataset_identity` | non-empty map (annotation manifest root, frame manifest root) |
| inherited requirements | `margin_m`, `sample_size_inputs`, `holdout_population`, `comparator_code_hash`, `artifact_hashes` |

Tests: `tests/test_rhan_atlas_preregistration_v2.py` (11 passing) cover every required field, invalid
values, resolved/unresolved rules, analysis-plan completeness, immutability, hash stability and
sensitivity, the legacy/v2 distinction, and the draft artifact's unfrozen state.

---

## 3. The draft artifact is not a preregistration

`14_VALIDATION/G5_PREREGISTRATION_DRAFT.json` (SHA-256
`0f32410caec6e4ad09a280344ac42336f19485c6b9756e2b144375970be08cbb` at creation) carries:

- `"status": "DRAFT - NOT FROZEN; CONVENTIONS NOT APPROVED"`;
- `"conventions_approved": false`;
- `"record": {..., "frozen": false, "sample_size": null, "sample_size_status": "unresolved"}`;
- the Stage 2 **recommendations** pre-populated as a template — explicitly pending S-01…S-11;
- a `missing_before_freeze` list naming every absent element.

The draft's canonical hash identifies the template. It must never be cited as a preregistration, and
`freeze()` on it would fail because the analysis plan, identities, artifact hashes and holdout are
absent.

`14_VALIDATION/G5_POWER_INPUTS_SKELETON.json` (SHA-256
`f28badd687c452c1c2486f05a8e247189983f5c35f7ccdc6e3ba976cf1d234ce` at creation) contains the
required-input structure with `null` values, the rejected inputs and the blockers. It contains no
estimated numbers by design.

---

## 4. Power arithmetic and its assumptions

Model version: `g5-paired-normal-approx-v1`.

```text
margin-free (two-sided):  n = ceil( ((z_{1-alpha/2} + z_power) * sd / effect)^2 )
margin-based (one-sided): n = ceil( ((z_{1-alpha}   + z_power) * sd / (effect - M))^2 )
```

Assumptions, all of which must be stated in any future frozen plan: paired per-sequence differences;
independent sequences (sequence is the sampling unit, frames nested); approximately normal
per-sequence ΔAP50; no multiplicity adjustment; no clustering inflation unless declared. A bounded
AP50 difference is not exactly normal, so the calculation is an approximation to be regenerated once
pilot data exist.

**Sidedness matters for the comparison.** Under rule A (`LCB > M`) the test is one-sided, so the
like-for-like margin-free design is one-sided (n = 14 for effect 0.20, sd 0.30), not the two-sided
n = 18. The margin alone therefore takes the requirement from **14 to 56** sequences at matched α.

### 4.1 Illustrative sensitivity (arithmetic only, not a requirement)

| Expected ΔAP50 | M | sd of paired Δ | Rule A (one-sided, margin-based) | Margin-free, one-sided | Margin-free, two-sided |
|---:|---:|---:|---:|---:|---:|
| 0.20 | 0.10 | 0.20 | 25 | 7 | 8 |
| 0.20 | 0.10 | 0.30 | 56 | 14 | 18 |
| 0.20 | 0.10 | 0.40 | 99 | 25 | 32 |
| 0.30 | 0.10 | 0.30 | 14 | 7 | 8 |

These are *what the arithmetic yields for hypothetical inputs*. They are not a plan, not a
recommendation of n, and not derived from any CO3D measurement. They show only how strongly the
requirement depends on the sd, which is exactly the quantity no pilot can currently estimate.

### 4.2 Why the sample size cannot be resolved

| Input | Status | Why |
|---|---|---|
| sd of paired per-sequence ΔAP50 | unavailable | needs a pilot with mask supervision and a trained candidate; masks not acquired (Stage 5 blocked), training not authorized (D-10) |
| expected ΔAP50 | unavailable | same |
| per-category sequence counts | unavailable | requires authorized annotation manifests |
| alpha, power, sidedness, exclusion rate, design effect | owner decision S-10 | not recorded |
| margin M | approved (D-02), not frozen | freeze happens with the artifact |

The Forge ≈1,300 figure is **not** an input: ADR-014 records it as REPORTED/UNVERIFIED, and the
current arithmetic shows it is orders of magnitude away from every plausible cell. The Stage 1D
McNemar **discordance** table is also rejected as an input: discordance is a paired *binary* quantity;
AP50 differences are continuous and require the sd of paired differences (with a design effect if
categories are treated as strata). Using discordance would understate or overstate n by an arbitrary
factor.

---

## 5. Freeze procedure (not executed)

| # | Step | Actor | Abort condition |
|---|---|---|---|
| 1 | Record S-01…S-11 and S-10 inputs in ADR-017 / approval package | owner | any convention or input blank |
| 2 | Complete a bounded pilot on **permitted development** sequences only (never the holdout) | agent, after D-01/D-10/R-02 | any pilot sequence appears in the exposure ledger as holdout-candidate |
| 3 | Compute n under the accepted estimand and rule; record every input and the model version | agent | any input missing or copied from the holdout |
| 4 | Fill the record: conventions, analysis plan, metric definitions, identities, artifact hashes, holdout name | agent | record fails `validate(require_frozen=True)` |
| 5 | `freeze()`; record canonical SHA-256 and UTC timestamp; store the artifact read-only | agent | hash changes after freeze |
| 6 | Embed the preregistration hash in the sealed holdout (Stage 6) and in the Stage 9 execution command | agent | mismatch |
| 7 | Any later deviation is appended to a deviation log and reported, never edited into the artifact | agent | an edit to the frozen artifact |

---

## 6. Guardrails verified in this stage

| Guardrail | Result |
|---|---|
| Nothing frozen | **PASS** — draft `frozen: false`, no n, no analysis plan, no identities |
| Modifications after freeze rejected | **PASS** — tested, including `verify_unchanged` |
| Sample size not invented | **PASS** — `null` with a recorded reason; a number while unresolved is rejected |
| Forge estimate not adopted | **PASS** — recorded as rejected input |
| McNemar discordance not reused | **PASS** — replaced by sd of paired differences in the model and documentation |
| No holdout-derived planning input | **PASS** — holdout unconstructed and unopened; skeleton forbids it |
| Recommendations not presented as approvals | **PASS** — `conventions_approved: false` and a missing-before-freeze list |
| Synthetic/illustrative numbers not called evidence | **PASS** — labelled arithmetic only |

---

## 7. Exit criteria

Stage 7 completes only when the record is frozen with: all nine conventions approved, a complete
analysis plan, model/dataset identities and artifact hashes, a named sealed holdout, and either a
resolved n with its inputs or — not acceptable for Stage 9 — an unresolved n. Stage 9 requires the
resolved form. Until then Stage 7 is **PARTIAL**, the contract cannot become normative, and no
confirmatory claim is possible.

---

## Provenance

- `rhan_atlas/evaluation/preregistration.py` (`G5V2PreregistrationRecord`, `CONVENTION_CHOICES`,
  `ANALYSIS_PLAN_KEYS`); `tests/test_rhan_atlas_preregistration_v2.py` (11 passed).
- `rhan_atlas/evaluation/power.py` (`g5-paired-normal-approx-v1`).
- `14_VALIDATION/G5_PREREGISTRATION_DRAFT.json`, `14_VALIDATION/G5_POWER_INPUTS_SKELETON.json`.
- `16_ARCHITECTURE_DECISIONS/ADR_014_EXPERIMENTAL_POWER_PLANNING.md`; ADR-016 D-09, D-2a.
- No freeze, no training, no holdout access. No commit. G5 NOT RUN.
