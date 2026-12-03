# G5-v2 — Owner Decision Record (2026-12-01) — Option B Selected

**Status:** OWNER DECISION RECORDED (Option B co-primary comparators) · **G5 NOT RUN** ·
**ADR-016 AMENDED (ADR-016-AMD-001)** · **`g5-eval-v2` STILL DRAFT (transcription pending)** ·
**G4 FAIL (unchanged)** · **U-01 OPEN** · **No data acquired, no model trained, no holdout opened** ·
**No commit**
**Date:** 2026-12-01
**Owner:** FerrariKazu (project owner)

> **Supersedes as decision record (comparator arrangement):** the Option A/B framing in
> `G5_COMPARATOR_AUDIT.md` §4 and the recommendation in `G5_DECISION_PACKAGE_2026-12-01.md` §2.
> Those documents are retained unaltered as proposal history. This record does not supersede
> `G5_OWNER_DECISION_RECORD_2026-11-28.md` (S-01…S-11, R-01…R-04), which remains in force.

---

## 0. Decision identifier mapping

| ID | Subject | Disposition |
|---|---|---|
| Option B | Co-primary comparators: ADR-016 prior-only + DINOv2 prototype flexible | **SELECTED by owner 2026-12-01** |
| Patch-energy | Diagnostic only; not co-primary | **NOT SELECTED** |
| Compound acceptance | LCB95(Δ₁) > +0.10 AND LCB95(Δ₂) > +0.10 | **APPROVED** |
| ADR-016 amendment | Preparation and implementation authorized | **AUTHORIZED** |
| Dev-data expansion | Preparation of ~800-frame expansion authorized (preparation only) | **AUTHORIZED (preparation)** |
| Execution boundaries | As listed in §6 | **RECORDED** |

---

## 1. Comparator arrangement (selected)

Two co-primary comparators:

1. **ADR-016 prior-only detector** — retained fixed-prior reference (§2.1 of the amendment).
2. **DINOv2 prototype flexible detector** — image-conditioned, training-free prototype approach
   (per-category mean unit tile features from train-partition GT boxes, 64 flexible proposals).

Patch-energy is not selected as a co-primary comparator. It may remain a diagnostic; it must not
replace either co-primary comparator. No substitution of another visual baseline without a new
owner decision.

---

## 2. Compound acceptance criterion (approved)

RHAN must outperform **both** co-primary comparators:

- Δ₁ = RHAN AP50 − prior-only AP50
- Δ₂ = RHAN AP50 − DINOv2 prototype AP50
- Pass requires **LCB95(Δ₁) > +0.10 AND LCB95(Δ₂) > +0.10**.

Failure against either comparator means the compound confirmatory criterion is not satisfied.
The +0.10 margin, existing alpha, power target, category set and S-02 aggregation remain
unchanged.

---

## 3. ADR-016 amendment (authorized)

The owner authorizes preparation and implementation of the ADR-016 amendment required to record
this comparator arrangement. The amendment must:

- Preserve the original ADR and its history. (Done: `ADR_016_AMENDMENT_001_COMPARATOR_CO_PRIMARY.md`
  amends §D-2 only; original ADR-016 untouched.)
- Define both co-primary comparators precisely. (§2 of the amendment.)
- Define the compound acceptance rule. (§3.)
- Bind the DINOv2 prototype implementation, configuration, backbone checkpoint and derived
  prototype artifacts by content hash when available. (§5.2; final hashes bound once the dev
  dataset and training population are authorized and frozen.)
- Document the shared-DINOv2-backbone limitation. (§5.3.)
- Specify how both paired analyses enter the confirmatory report. (§6.)
- Preserve the existing prior-only comparator rather than silently replacing it. (§2.1, §7.)

The amendment is recorded in the ADR index (`ADR_INDEX.md`, row ADR-016-AMD-001).

---

## 4. Statistical requirements (recorded)

- Formally evaluate the intersection-union testing interpretation of the compound rule. (Amendment
  §4; `G5_COMPARATOR_STATISTICAL_ANALYSIS.md`.)
- Determine whether testing both component hypotheses at the existing one-sided alpha controls
  Type-I error for the all-must-pass decision: **yes, under IUT, without dividing alpha by two.**
- Simulate joint power under plausible correlations between the two paired comparisons, using the
  actual S-02/S-09 aggregation and the small-category bootstrap concerns.
- Do not change the inference procedure or claim adequate power without evidence. Power remains
  unresolved until a trained-model pilot provides marginal and joint estimates.

---

## 5. Comparator implementation and freezing (recorded)

Audit the DINOv2 prototype implementation and verify the items in amendment §5.1. No substitution
of another visual baseline without a new owner decision. Final comparator artifact hashes bound
once the development dataset and training population are authorized and frozen.

---

## 6. Execution boundaries (recorded)

### Authorized

- Option B comparator arrangement.
- ADR-016 amendment (ADR-016-AMD-001).
- Updated comparator specification and statistical protocol.
- Preparation of the development-data expansion authorization package.

### Unauthorized (remain so)

- Expanded development-data acquisition.
- Actual RHAN or comparator training.
- Validation calibration.
- H-7 preregistration.
- H-8 holdout opening.
- Holdout plaintext access.
- Confirmatory G5 evaluation.

D-10 remains in force within its existing scope. No holdout data may be used for training,
calibration, model selection or tuning.

---

## 7. Development-data expansion (preparation only)

Continue preparing the proposed approximately 800-frame development training expansion. Prepare the
exact sequence manifest, category distribution, eight-frame sampling plan, leakage checks,
annotation provenance, storage plan and licensing documentation. Prepare the R-01, R-02, data-use,
licensing and storage authorization records. Do not acquire expanded data or change the
development split until the required authorizations are recorded.

See `G5_DEV_DATA_EXPANSION_AUTHORIZATION_PACKAGE.md` and
`G5_DEV_DATA_EXPANSION_AUTHORIZATION_RECORDS.json`.

---

## 8. What this record does not change

G5 remains NOT RUN. G4 remains FAIL. U-01 remains OPEN. Wave 4 remains BLOCKED. ADR-016's pending
authorization decisions (D-01, D-10, D-11, D-14) remain pending except where separately recorded.
`g5-eval-v2` remains DRAFT. No data was acquired, no model trained, no holdout opened, no commit
made. All historical findings preserved. No threshold or margin changed.

---

## 9. Provenance

- Owner decision memo, 2026-12-01 (this record transcribes it).
- `ADR_016_AMENDMENT_001_COMPARATOR_CO_PRIMARY.md`.
- `14_VALIDATION/G5_DECISION_PACKAGE_2026-12-01.md` (prior package; Option B recommended).
- `14_VALIDATION/G5_COMPARATOR_AUDIT.md`, `G5_COMPARATOR_DEV_BENCHMARK.md`.
- No commit. No unrelated ADR modifications.