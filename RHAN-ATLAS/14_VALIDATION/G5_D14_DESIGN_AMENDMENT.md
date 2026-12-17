# D-14 Design Amendment — Owner-Approved 2026-11-29

**Status:** **OD-D14-1 … OD-D14-6 OWNER-APPROVED 2026-11-29** · **H-0 NOT FROZEN** ·
**NO RESERVATION** · **NO SEALING** ·
**NO ACQUISITION** · **NO TRAINING** · **NO CALIBRATION** · **NO HOLDOUT OPENED** ·
**G5 NOT RUN** · **G4 FAIL (unchanged)** · **U-01 OPEN** · **Wave 4 BLOCKED** · **ADR-016 PROPOSED**
**Date:** 2026-11-28
**Predecessors:** `G5_D14_SOURCE_INDEPENDENCE_ASSESSMENT.md`, `G5_HOLDOUT_FEASIBILITY_REPORT.md`,
`G5_HOLDOUT_RESERVATION_DRAFT.md`, `G5_NEAR_DUPLICATE_AUDIT_SPEC.md`,
`G5_CRITICAL_PATH_RECONCILIATION.md` §6/§14, `G5_OWNER_DECISION_RECORD_2026-11-28.md`,
`G5_OWNER_DECISION_PACKAGE.md` §2.6/§3/§4.
**Scope:** D-14 design closure only. Does not reopen ADR-016, S-02, S-03, S-09, the +0.10 margin,
the near-duplicate thresholds, or any unrelated architecture decision.

> **Approval record (2026-11-29).** The owner approved **OD-D14-1 … OD-D14-6** with the exact
> scope written in §B, and separately approved the R-04 reclassification (§D.1) and the G4/G5
> wording correction (§D.2). This document is retained as the approved amendment text; the
> proposal wording below is preserved unchanged as its history. Approval does **not** freeze H-0,
> does not freeze the preregistration, and does not reserve, seal, audit, acquire, train, calibrate
> or open a holdout. The feasibility numbers remain metadata capacity, not verified eligibility.
> The authoritative approval record is `G5_OWNER_DECISION_RECORD_2026-11-28.md` §17.

---

## A. Proposed D-14 amendment

### A.1 Current D-14 wording (as recorded in ADR-016)

> "The confirmatory holdout may be constructed from [unused banana / unused upstream CO3D /
> uCO3D], sequence-disjoint from all 120 historically exposed sequences, sealed with provenance
> hashes and access control, and opened once."

### A.2 Amended wording (proposed, pending owner approval)

> **No locally acquired CO3D sequence is confirmatory-eligible.** The confirmatory holdout is
> drawn from fresh upstream CO3D v2 test-split sequences not among the 1,019 exposed sequences,
> reserved by a frozen canonical rule and sealed by a named custodian before G5 training
> begins. uCO3D is authorised only as a fallback under a separate ADR and licence record, and
> only after its own near-duplicate audit against the full exposed set.
>
> **Eligibility floor.** A sequence is eligible for the confirmatory population only if it
> carries at least **3 protocol-listed frames** (the authoritative few-view test list's frame
> count). A pre-declared sensitivity population is defined at **at least 6 protocol-listed
> frames** and reported alongside the primary analysis. No sequence with fewer than 3
> protocol-listed frames is admitted.
>
> **Category set.** All ten original categories (apple, banana, bottle, bowl, cake, cup, donut,
> orange, sandwich, vase) are retained. No category is removed to improve feasibility.
>
> **Many-view reserve.** The ten `set_lists_manyview_test_0` sequences (one per category) are
> **excluded** from the confirmatory population and preserved as a documented protocol reserve.
> Admitting them requires a recorded protocol-mixing decision; it is not a capacity tweak.
>
> **Sample-size design.** The original n = 100–200 / 10–20-per-category requirement is
> **reopened**. The design permits unequal per-category sample counts, constrained by:
> (i) post-audit clean sequence capacity; (ii) all ten categories represented; (iii)
> development-only estimates of paired per-sequence AP50 variability; (iv) a prospective power
> calculation for the actual S-02 category-balanced estimand under S-09 Rule A.
>
> **Stop condition.** If available capacity cannot achieve the preregistered power, the study
> reports the achievable minimum detectable effect (Option B) or obtains a separately
> authorised source (uCO3D under D-11). The +0.10 margin, the confidence level, the category
> set, and the many-view exclusion are **not** relaxed to rescue feasibility.

### A.3 What changes in D-14

| D-14 element | Before amendment | After amendment (proposed) |
|---|---|---|
| Source | fresh upstream CO3D v2 test split (unchanged) | unchanged |
| Frame floor | undecided (owner decision) | ≥ 3 protocol-listed frames (primary); ≥ 6 (sensitivity) |
| Category set | ten categories (unchanged) | ten categories (unchanged) |
| Many-view sequences | held as documented reserve (undecided) | excluded from confirmatory population; documented reserve |
| n requirement | 100–200 / 10–20 per category | reopened; unequal per-category counts permitted, constrained by capacity + power |
| Margin | +0.10 (D-02, unchanged) | +0.10 (unchanged) |
| Reopen clause | if audited pool < 10 in any category | retained, plus: if capacity cannot achieve preregistered power |

### A.4 What the amendment does not change

- ADR-016 text (D-02…D-15 approved decisions untouched; D-01/D-10/D-11/D-14 status
  unchanged until approved).
- S-02 estimand (category-balanced macro of per-sequence AP50).
- S-03 empty-GT policy (zero GT-free sequences in confirmatory population).
- S-09 Rule A (LCB95(Δ) > M).
- The +0.10 margin (D-02).
- Near-duplicate thresholds (provisional, owner-frozen separately under H-2a).
- The ten categories.
- The many-view exclusion default (they remain excluded; admission requires a separate decision).

---

## B. Exact owner decisions — APPROVED 2026-11-29

Each decision below is **OWNER-APPROVED 2026-11-29** with the scope written here; the original
proposal framing is preserved as history. The approval record is
`G5_OWNER_DECISION_RECORD_2026-11-28.md` §17.

### OD-D14-1 — Primary eligibility floor

- **Proposed decision:** adopt **≥ 3 protocol-listed frames** as the primary eligibility floor
  for confirmatory sequences.
- **Rationale:** the few-view test list is the authoritative definition of the evaluation unit;
  its length is the protocol's frame budget. A floor above 3 removes protocol-conforming
  sequences for having few annotated views, not for being invalid. Per-sequence AP50 is defined
  over whatever frames the sequence lists.
- **Consequence:** the full free pool (316) is eligible at the metadata level; bowl has 10
  sequences with zero margin for audit exclusion. The floor is not the binding constraint;
  bowl's total capacity is.
- **Reversible:** yes, until H-0 is frozen.

### OD-D14-2 — Pre-declared sensitivity population

- **Proposed decision:** adopt **≥ 6 protocol-listed frames** as a pre-declared sensitivity
  population, reported alongside the primary analysis. The ≥ 6 population (194 sequences) is
  not the primary analysis and does not redefine the estimand.
- **Rationale:** preserves the comparison between sparse and dense captures without letting
  the denser subset redefine the primary population. The ≥ 6 floor was inherited from
  role-construction (2 complementary + 1 duplicate + 1 near-duplicate + 1 foreign + 3 additional
  frames) and is a legitimate sensitivity check, not an evaluation validity rule.
- **Consequence:** bowl has 9 sequences at ≥ 6, so the sensitivity analysis cannot have
  n = 10 in bowl. This is reported, not hidden.
- **Reversible:** yes, until H-0 is frozen.

### OD-D14-3 — Many-view exclusion

- **Proposed decision:** exclude all ten `set_lists_manyview_test_0` sequences from the
  confirmatory population; preserve them as a documented protocol reserve.
- **Rationale:** they belong to a different CO3D protocol (many-view), are the only ~100-frame
  sequences in the test population, and mixing protocols would raise every frame count below
  without improving independence. Admitting them is a protocol-mixing decision, not capacity.
- **Consequence:** the free pool remains 316; bowl stays at 10. No capacity is gained.
- **Reversible:** yes, but only by a recorded protocol-mixing decision, not by convenience.

### OD-D14-4 — Category set preservation

- **Proposed decision:** retain all ten original categories. No category is removed to improve
  sample feasibility.
- **Rationale:** S-02's category-balanced estimand is defined over the ten categories; dropping
  a category changes the estimand and would be a post-hoc rescue.
- **Consequence:** bowl (10 free) remains the binding category. The design must accommodate
  unequal per-category counts rather than drop bowl.
- **Reversible:** no — changing the category set changes S-02 and requires a new decision ID.

### OD-D14-5 — Reopen n requirement (unequal per-category counts)

- **Proposed decision:** replace D-14's "n = 100–200 / 10–20 per category" with a design
  allowing unequal per-category sample counts, constrained by:
  1. post-audit clean sequence capacity (per category, after H-2);
  2. all ten categories represented (≥ 1 sequence each);
  3. development-only estimates of paired per-sequence AP50 variability (σ);
  4. a prospective power calculation for the actual S-02 estimand under S-09 Rule A.
- **Rationale:** the balanced ceiling (100) is unreachable after any audit exclusion; bowl
  cannot reach 20. Unequal counts reflect the actual capacity and are handled by the two-stage
  mean (S-02), not by pooling frames.
- **Consequence:** n is no longer a single number; it is a vector (n_apple, …, n_vase) with
  total N = Σ n_i, determined by capacity and power, not by a round number.
- **Reversible:** the design choice is reversible until freeze; the capacity constraint is
  physical.

### OD-D14-6 — Explicit stop condition

- **Proposed decision:** if available capacity cannot achieve the preregistered power, the study
  reports the achievable minimum detectable effect (Option B, fixed-pool design) or obtains a
  separately authorised source (uCO3D under D-11). The +0.10 margin, the confidence level,
  the category set, and the many-view exclusion are **not** relaxed.
- **Rationale:** prevents a post-hoc rescue (reducing the margin, changing α, dropping a
  category, admitting many-view sequences) from being presented as a design choice.
- **Consequence:** the study may end with an MDE report rather than a power claim. That is an
  honest outcome, not a failure of the analysis.
- **Reversible:** no — the stop condition is a guardrail, not a preference.

---

## C. Sample-size and power-analysis methodology

### C.1 Why pilot variance alone does not specify sample size

The development pilot estimates two quantities: σ (standard deviation of paired per-sequence
ΔAP50 between candidate and comparator) and Δ̂ (point estimate of the paired mean difference).
Neither alone determines n. A complete power calculation requires all of:

| Input | Source | Status |
|---|---|---|
| Significance level α | owner-fixed (0.05, one-sided, per Rule A) | **owner-fixed now** |
| Target power | owner-fixed (0.80) | **owner-fixed now** |
| Margin M | D-02 (+0.10, unchanged) | approved, frozen only in preregistration |
| Expected effect Δ_true | development pilot | estimated at pilot |
| Variance σ | development pilot | estimated at pilot, with uncertainty |
| Design effect | category-stratified analysis | recorded before calculation, or conservative default fixed before |
| Exclusion / missing-data rate | observed in pilot | estimated at pilot |
| Per-category sample sizes n_i | post-audit clean capacity | physical constraint |
| Test procedure | paired sequence bootstrap, 1,000 resamples, percentile | fixed |

Pilot variance alone is insufficient because:

1. **It is a point estimate with sampling uncertainty.** A single σ̂ from a finite development
   pilot has a confidence interval. Using σ̂ directly underestimates the required n when the
   true σ is larger. The planning must use a conservative upper bound (see C.5).
2. **It does not specify the margin.** The margin M = +0.10 is fixed by D-02 independently
   of any pilot. The planning gap is Δ_true − M, not Δ_true. A pilot estimating σ says nothing
   about whether Δ_true exceeds M by enough.
3. **It does not account for the category-stratified design.** The S-02 estimand is a
   two-stage mean (per-sequence within category, then unweighted over categories). The variance
   of this estimand depends on per-category sample sizes n_i and per-category variances σ_i,
   not on a single pooled σ. A pilot that reports one σ for the whole population ignores the
   stratification.
4. **It does not handle exclusions.** The pilot sequences are development sequences; the
   confirmatory population has different exclusion rates (GT-free, contract failures, audit
   exclusions). The planning must inflate n for expected exclusions.
5. **It does not handle the design effect.** Clustering within categories (sequences from the
   same capture style) inflates the effective variance. If the design effect is not estimable
   from the pilot, a conservative value must be fixed *before* the calculation.
6. **It cannot be validated against the confirmatory population.** The confirmatory holdout is
   never used for planning. The pilot's σ is a development estimate that may not transfer; this
   is an additional, unquantified uncertainty that the planning must acknowledge, not ignore.

### C.2 Candidate alternative effects vs. the required margin

The margin M = +0.10 (D-02) is the acceptance threshold and is not changed. The "alternative
effects" below are candidate true effect sizes (Δ_true) that the study might detect. The
planning gap is δ = Δ_true − M. Rule A requires LCB95(Δ) > M, so the test must distinguish
Δ_true from M, not from zero.

Planning arithmetic (paired normal approximation, one-sided α = 0.05, power = 0.80,
σ = 0.30, design effect = 1.0, no exclusion inflation):

| Assumed Δ_true | Margin M | Gap δ = Δ_true − M | Sequences needed (n) | Feasible with 316? | Feasible with bowl (10)? |
|---|---|---|---:|---|---|
| +0.12 | +0.10 | 0.02 | ~1,392 | No | No |
| +0.15 | +0.10 | 0.05 | ~223 | Yes (total) | No (needs 23/category) |
| +0.20 | +0.10 | 0.10 | ~56 | Yes | Yes (6/category) |

With σ = 0.20:

| Assumed Δ_true | Gap δ | Sequences needed (n) |
|---|---|---:|
| +0.12 | 0.02 | ~619 |
| +0.15 | 0.05 | ~99 |
| +0.20 | 0.10 | ~25 |

**The same arithmetic under the unequal design actually available** (SE = (1/k)·sqrt(Σ σ²/n_i),
design effect 1.0, equal σ assumed for illustration only). Per-category counts are the §2 free
counts at floor ≥ 3: 30/40/30/**10**/38/40/18/40/30/40, total 316:

| Per-category counts | Σ n | SE (σ = 0.30) | Balanced-equivalent N | Power Δ = +0.12 | +0.15 | +0.20 |
|---|---:|---:|---:|---:|---:|---:|
| 30/40/30/10/38/40/18/40/30/40 (metadata pool) | 316 | 0.0185 | 262 | 0.286 | 0.854 | 0.9999 |
| bowl loses 1, others unchanged | 315 | 0.0188 | 255 | 0.281 | 0.845 | 0.9999 |
| 10 % proportional audit loss | 288 | 0.0196 | 235 | 0.267 | 0.819 | 0.9997 |
| balanced n = 10 per category | 100 | 0.0300 | 100 | 0.164 | 0.509 | 0.954 |

**Three things this table establishes.**

1. Unequal counts are **not** a power penalty relative to the balanced design — they are a power
   *gain*, because the design keeps 316 sequences instead of 100. The binding cost is bowl's
   n = 10, which is why the low-variance categories cannot rescue the estimand: SE is dominated
   by the smallest n_i through the 1/n_i term.
2. At σ = 0.30 the available design is adequately powered for Δ_true ≈ +0.15 and above, and is
   **badly underpowered for Δ_true ≈ +0.12** (power ≈ 0.29). No feasible n fixes a +0.12 effect:
   that is the stop condition, not a tuning problem.
3. Audit loss moves power only slightly (0.854 → 0.819 under a 10 % loss) because the loss is
   spread across categories. A **single bowl exclusion** costs less power than it costs D-14's
   ten-per-category rule — the rule, not the power, is what breaks first.

**Interpretation, on the design actually available.** Power is decided almost entirely by which
Δ_true is frozen, not by how the sequences are allocated. At σ = 0.30 the pool supports +0.15
and +0.20 and fails +0.12 outright; bowl's n = 10 costs roughly 3 % of power against the same
design with bowl at 40. (The equal-allocation column above reads differently — +0.15 "needs
223 sequences, i.e. 23 per category" — because equal allocation forces every category up to
the largest requirement. That is the design OD-D14-5 replaces, and it is why the two views of
+0.15 must not be conflated.) The planning question is therefore not "how many sequences can be
found" but "which alternative effect the owner froze before the pilot". If the pilot lands near
+0.12, no admissible source in the pool rescues the study; that is what OD-D14-6 exists to say.

The balanced rows above reproduce exactly from `rhan_atlas/evaluation/power.py::
margin_based_sample_size` (verified: +0.12/σ0.20 → 619; +0.12/σ0.30 → 1392; +0.15/σ0.20 → 99;
+0.15/σ0.30 → 223; +0.20/σ0.20 → 25; +0.20/σ0.30 → 56). The unequal-design table is the same
normal approximation with the per-category SE formula below; no repository helper implements it
yet, and one is **not** added by this amendment (see §E.2).

**The alternative effect is not chosen to fit capacity.** The pilot estimates Δ_true from
development data. If the pilot's Δ̂ is +0.12, the study is underpowered at any feasible n
— that is a stop condition (OD-D14-6), not a reason to assume +0.20. The owner must freeze
the planning assumption (expected effect or a conservative lower bound) **before** the pilot
analysis, and the pilot may only refine it within the pre-specified range. Choosing the
effect size after seeing the pilot's n would be a post-hoc rescue.

### C.3 Power estimation with the actual category-balanced paired estimator

**Estimand.** The S-02 category-balanced macro of per-sequence AP50: compute one AP50 per
sequence, average within category, then average the category means with equal weight. The paired
difference Δ = CB_AP50(candidate) − CB_AP50(comparator) is the gate statistic.

**Bootstrap (S-09).** Paired sequence-level bootstrap: resample sequences independently within
each category with the observed per-category count, apply the same resampled indices to both
arms, recompute the two-stage category-balanced paired difference in every replicate.
1,000 resamples, percentile method, 5th percentile = LCB95(Δ). Pass requires LCB95(Δ) > M.

**Power formula.** Under the alternative (true paired difference Δ_true, true variance σ² of
the paired difference):

```
SE(Δ̂) = sqrt( (1/k²) × Σ_i (σ_i² / n_i) × DE )
```

where k = number of categories (10), σ_i = within-category sd of paired differences,
n_i = per-category sample size (post-audit clean count), DE = design effect (clustering).

The test statistic under the alternative: Z = (Δ̂ − M) / SE(Δ̂). Under H₁ (Δ = Δ_true):

```
Power = Φ( (Δ_true − M) / SE − z_{1−α} )
```

where z_{1−α} = 1.645 (one-sided, α = 0.05) and Φ is the standard normal CDF.

**Unequal category sample sizes.** The formula uses the actual per-category n_i, not a
balanced n. Categories with fewer sequences (bowl: 10, donut: 18) contribute more variance
per unit of total N than categories with many sequences (vase: 40). The power calculation
must use the actual post-audit counts, not a nominal 10-per-category design. This is the key
change from D-14's original balanced design.

**Planning procedure:**

1. Fix α = 0.05 (one-sided), power = 0.80, M = +0.10 (owner-fixed, not from pilot).
2. Obtain post-audit per-category clean counts n_i (H-2 output).
3. Run the development pilot to estimate σ_i (per-category) and Δ̂.
4. Compute SE using the formula above with conservative σ (C.5).
5. Compute power. If power ≥ 0.80 at the available n_i, proceed. If not, invoke the stop
   condition (OD-D14-6).
6. Record every input (α, power, M, σ_i, Δ̂, DE, n_i, exclusion rate, equation version) in
   the preregistration. No sample-size claim exists until this record is frozen.

### C.4 Bootstrap procedure for the confirmatory analysis

The confirmatory analysis uses the S-09 bootstrap, not a normal approximation. The power
calculation (C.3) uses the normal approximation as a planning tool; the actual analysis uses:

1. Paired sequence-level bootstrap over the S-02 estimand (1,000 resamples, percentile,
   fixed seed).
2. LCB95(Δ) = 5th percentile of the bootstrap Δ distribution.
3. Pass: LCB95(Δ) > M (+0.10).

The normal approximation in C.3 is a planning convenience. The actual test is the bootstrap.
The planning and the analysis must use the same estimand and the same pairing; the normal
approximation is an upper bound on power (the bootstrap is slightly conservative).

### C.5 Uncertainty in the pilot variance estimate

The pilot provides σ̂_i (per-category sd of paired differences) and Δ̂. These are estimates
with sampling variability. Handle as follows:

1. **Conservative σ.** Use σ_plan = max(σ̂_i, σ_lower_bound) where σ_lower_bound is a
   pre-specified minimum (e.g., 0.15, based on the illustrative range in the feasibility
   report). If the pilot's σ̂ is below the bound, use the bound. This prevents an
   optimistically low variance from inflating power.
2. **Upper confidence bound.** Report σ̂_i with a one-sided 95% upper confidence bound
   (σ̂_i × sqrt(χ²_{0.95, df} / df) or bootstrap). Use the upper bound in the planning
   calculation. This is conservative but honest.
3. **Sensitivity analysis.** Report power at σ ∈ {0.20, 0.30, 0.40} to show how sensitive
   the conclusion is to the variance estimate. If power drops below 0.80 at σ = 0.30, the
   study is fragile.
4. **Design effect.** If the design effect (clustering within categories) cannot be estimated
   from the pilot, fix a conservative value (e.g., DE = 1.5) before the calculation. Do not
   estimate it post-hoc to improve power.
5. **Exclusion rate.** Inflate n by 1/(1 − r) where r is the observed exclusion rate in the
   pilot (or a conservative default if unobserved). Report the inflated and uninflated n.
6. **Transfer uncertainty.** Acknowledge in the preregistration that σ and Δ_true are
   development estimates that may not transfer to the confirmatory population. The planning
   does not claim to have measured confirmatory variance.

### C.6 What the pilot may and may not do

**May:**
- Estimate σ_i and Δ̂ on permitted development sequences.
- Estimate the exclusion rate and design effect.
- Provide a planning input for n.

**May not:**
- Choose among model variants, tune thresholds, or select the estimand.
- Revise the acceptance rule or the margin.
- Use confirmatory holdout data for any purpose.
- Be reused for planning if the model changes after the pilot (a new pilot is required).

---

## D. Revised dependency sequence

### D.1 R-04 analysis

**Inspection of R-04's definition.** R-04 maps to `confirmatory_holdout` and requests:
reserve, audit, seal, one opening. The request text (`G5_EXTERNAL_AUTHORIZATION_AUDIT.md` §4)
asks for: (1) authorised source partitions and exclusion of the 120 exposed; (2) custodian
identity and access grant/logging procedure; (3) single-use confirmation; (4) infrastructure
failure handling (recorded deviation).

**Classification.** R-04 conflates two distinct things:

1. **Institutional authorization paperwork** — permission to use CO3D data for a confirmatory
   evaluation. This is covered by the previously established professor permission (verbal
   approval for non-commercial academic research on CO3D v2, instrument E). The data-use
   authorization aspect of R-04 does not require a new institutional instrument beyond what
   the professor permission already provides.
2. **Substantive custody and integrity controls** — (2) custodian identity and access
   procedure, (3) single-use rule, (4) deviation policy, plus sealing, content-addressed
   manifest, append-only access ledger, quarantine checks. These are not paperwork; they are
   controls that must exist regardless of authorization.

**Decision.** R-04 is **removed as a critical-path administrative authorization blocker**.
The institutional authorization aspect is satisfied by the professor permission. The
substantive custody/integrity controls are **identified separately** as named prerequisites
that remain on the critical path:

| Control | Description | Status |
|---|---|---|
| Custodian appointment | Named individual with custody responsibility | Required, not yet named |
| Sealing protocol | Content-addressed manifest, append-only access ledger | Specified (H-3), not executed |
| One-shot opening | Single opening with recorded deviation policy | Specified (H-8), not executed |
| Quarantine checks | `QuarantineRegistry.require_clear` on every manifest build | Implemented, fail-closed |
| Access ledger | Append-only record of every holdout access | Specified, not yet created |

These controls are **not** "administrative blockers" and are not removed. They are genuine
integrity requirements. What is removed is the framing of R-04 as an institutional
authorization gate that must be "granted" before any holdout work can begin.

### D.2 G4 prerequisite correction

**Correction.** G4 is **not** a prerequisite for executing G5. The dependency is:

1. **Execution dependency: none.** No G5 entry condition names G4. G5 consumes images, boxes,
   masks, and a trained detection head. None of these depends on the FL-RBPF posterior.
   G5 can be prepared and executed while G4 is FAIL.
2. **Claim dependency: total.** By the cumulative acceptance rule, a G5 PASS cannot be
   *claimed* as gate progress while G4 fails. G5 may reach a verdict, but the programme
   cannot record "G5 PASS" as an advance, cannot use it to justify Wave 4, and cannot cite
   it as evidence that the perception layer is validated end-to-end.

**Wording to correct.** Any document that states or implies "G4 blocks G5 execution" or
"G5 is blocked on G4" (in the execution sense) must be corrected to "G4 blocks claiming a
G5 PASS, not G5 execution." Specifically:

- `G5_HOLDOUT_FEASIBILITY_REPORT.md` §8 row 14: change from "G4 gate — a G5 PASS cannot be
  claimed while G4 fails | gate | FAIL" to "G4 gate — blocks *claiming* a G5 PASS, not G5
  execution | gate | FAIL (measured)".
- `G5_HOLDOUT_RESERVATION_DRAFT.md` §5 (D-14 decision point): add a sentence clarifying
  that G4 FAIL does not block G5 execution, only the claim.
- `G5_CRITICAL_PATH_RECONCILIATION.md` §10 entry conditions: already correct (no G4 in the
  list); §14 already states this. No change needed beyond cross-reference.
- `ACCEPTANCE_MATRIX.md`: the cumulative rule was already correct (it speaks of claiming), but
  the G5 gate row implied G4 blocked the gate itself. **Applied in v1.8** — the row now states
  the execution/claim distinction explicitly.
- `WAVE_03_G5_EXTERNAL_BLOCKERS.md`, `WAVE_03_G5_V2_EVALUATION.md`,
  `WAVE_03_G5_CLOSURE_PROPOSAL.md`: "Wave 4 remains blocked on G3/G4/G5" is correct
  (Wave 4, not G5 execution). No change needed.

### D.3 Revised unblocking sequence

| Step | Work | Gate | Owner input | Changed? |
|---|---|---|---|---|
| 0 | Reconciliation (classification, registry, reports) | done | none | — |
| 1 | Data-use and storage record (R-01) | R-01 → D-01 record | written, attributed | — |
| 2 | Evaluation semantics recorded (S-01…S-11) | already recorded (owner record 2026-11-28) | done | — |
| 3 | Mask acquisition and supervision build | R-02 | approval + budget | — |
| 4 | D-14 amendment (this document) | owner approval of OD-D14-1…6 | approval | **new** |
| 5 | Frame floor frozen (H-0) | H-0 | owner signature | **new** (was step 4) |
| 6 | Reserve + audit + seal holdout | custodian (H-1…H-4) | custodian named | R-04 no longer a blocker (§D.1) |
| 7 | Train candidate + comparator, freeze calibration | D-10, R-03, H-5 | approval + compute | — |
| 8 | Power pilot on development data → n (or Option B MDE) | H-6 | none beyond 1–7 | — |
| 9 | Freeze preregistration | H-7 | signature | — |
| 10 | Execute G5 once | H-8, H-9 | custodian opens | G4 FAIL does not block execution |

Steps 3–6 are concurrent-eligible; **6 must finish before 7**, and 7 must finish before 8.

**Key changes from the prior sequence:**
- R-04 is no longer a critical-path *authorization* blocker (§D.1). The custody/integrity
  controls remain as named prerequisites within step 6.
- G4 FAIL is not in the G5 execution path (§D.2). It blocks claiming a G5 PASS, not
  execution.
- D-14 amendment (step 4) and frame-floor freeze (step 5) are new explicit steps before
  reservation.

---

## E. Exact document changes and test changes required

### E.1 Document changes

| # | Document | Change | Priority |
|---|---|---|---|
| 1 | `G5_HOLDOUT_RESERVATION_DRAFT.md` | Add amendment status line (D-14 amendment proposed, not approved); update H-0 rule to reference ≥3 primary / ≥6 sensitivity floors; update capacity table to note unequal per-category design; add many-view reserve exclusion clause | High |
| 2 | `G5_HOLDOUT_FEASIBILITY_REPORT.md` | §3: record the recommended floor as proposed (OD-D14-1/2); §5: update capacity table with unequal-count design; §8 row 14: correct G4 wording (§D.2); §8: remove R-04 as authorization blocker, list custody controls separately | High |
| 3 | `G5_NEAR_DUPLICATE_AUDIT_SPEC.md` | New §10: interaction with this amendment (one audit, two reported tiers; surviving `n_i` feed the power calculation; stop condition forbids loosening a threshold); R-04 reference repointed to the custody chain | Medium |
| 4 | `G5_CRITICAL_PATH_RECONCILIATION.md` | Header addendum note; §3 R-04 row reclassified; §10 entry item 3 (R-04 removed as an entry requirement, custody items named); §11 row 5 and a superseded-in-part note; new §15 (proposed decisions, R-04 decomposition, revised sequence) | High |
| 5 | `G5_D14_SOURCE_INDEPENDENCE_ASSESSMENT.md` | §5: note that the amendment is now proposed, summarise its six decisions and the R-04 reclassification, and state that §2's capacity table is unchanged | Medium |
| 6 | `G5_OWNER_DECISION_PACKAGE.md` | **No edit.** It is deliberately retained unaltered as proposal history; the recording note at its head already names the decision record as authoritative, and §16 of that record now carries the proposed D-14 decisions | None |
| 7 | `G5_OWNER_DECISION_RECORD_2026-11-28.md` | New §16: OD-D14-1…6 recorded as *proposed, not approved*; R-04 reclassification table; G4 wording correction | High |
| 8 | `G5_EXTERNAL_AUTHORIZATION_AUDIT.md` | §3 `confirmatory_holdout` row reclassified; R-04 request text annotated (original text preserved) | Medium |
| 9 | `ACCEPTANCE_MATRIX.md` | v1.8; G5 row states the G4 execution/claim distinction; new D-14 design amendment row | High |
| 10 | `VERIFICATION_LOG.md` | Addendum v2.5 (proposed decisions, power arithmetic and its reproduction, R-04 reclassification, documents touched, test counts) | Medium |
| 11 | `G5_HOLDOUT_POOL_DRAFT.json` | No change to the artifact (it is metadata-only and floor-agnostic). The amendment is a design document, not a data change. | None |
| 12 | `rhan_atlas/data/holdout_pool.py` | No code change required for the design amendment. If the owner approves OD-D14-1, add a `three_frame` eligibility rule and a `frame_floor` parameter to `build_candidate_pool`. Until then, the existing `any`/`six_frame`/`eight_frame` rules remain. | None (pending approval) |

### E.2 Test changes required

| # | Test file | Change | Priority |
|---|---|---|---|
| 1 | `tests/test_rhan_atlas_g5_holdout_pool.py` | Add test: `three_frame` eligibility rule excludes sequences with < 3 valid frames (when OD-D14-1 is approved and implemented) | High (after approval) |
| 2 | `tests/test_rhan_atlas_g5_holdout_pool.py` | Add test: many-view sequences excluded from confirmatory population when `test_sequence_ids` includes only few-view IDs (already partially covered by `test_authoritative_partition_replaces_the_proxy_split`) | Medium |
| 3 | `tests/test_rhan_atlas_g5_holdout_pool.py` | Add test: `select_evaluation_subset` with unequal per-category n (e.g., n_per_category as a dict) — requires a code change to support unequal counts; currently only scalar n is supported | High (after approval) |
| 4 | New: `tests/test_rhan_atlas_g5_power_unequal.py` | Power calculation with unequal per-category sample sizes: verify SE formula, power formula, and that bowl's small n dominates the variance | Medium |
| 5 | New: `tests/test_rhan_atlas_g5_stop_condition.py` | Stop condition triggers when available capacity cannot achieve preregistered power; verify no margin reduction, no category drop, no many-view admission | Medium |
| 6 | `tests/test_rhan_atlas_g5_holdout_pool.py` | Add test: frame threshold table includes ≥3 and ≥6 floors (already supported via `thresholds` parameter) | Low |

**Code changes that would be required if OD-D14-1…6 are approved (not made now):**

1. `rhan_atlas/data/holdout_pool.py`: add `three_frame` to the eligibility rules; add `frame_floor` parameter to `build_candidate_pool` (currently `eligibility` is a string rule, not a numeric floor); add `per_category_n` (dict) support to `select_evaluation_subset` (currently scalar `n_per_category`).
2. `rhan_atlas/evaluation/power.py`: add `unequal_category_power()` function implementing the SE formula in C.3; add `stop_condition_check()` function.
3. `rhan_atlas/data/holdout_pool.py`: add `manyview_reserve` field to the pool manifest (currently the ten IDs are in `reconciliation.extra_in_proxy`).

---

## F. Remaining genuine owner decisions, with consequences

After this amendment, the following remain as genuine owner decisions. None can be resolved by
this document.

### F.1 — Approve or reject OD-D14-1…6 (this amendment)

- **Consequence of approval:** H-0 can be frozen; reservation can proceed; the stop condition
  becomes a guardrail.
- **Consequence of rejection:** D-14 remains unamended; the feasibility finding (D-14
  unreachable) stands; the owner must propose an alternative (drop categories, reduce n, admit
  many-view, or move to uCO3D).
- **Consequence of partial approval:** any subset of the six is recordable, but OD-D14-5
  (unequal counts) depends on OD-D14-1 (floor) and OD-D14-4 (categories). OD-D14-6 (stop
  condition) depends on OD-D14-5.

### F.2 — Approve the R-04 reclassification (§D.1)

- **Consequence of approval:** R-04 is removed as an authorization blocker; custody controls
  remain as named prerequisites. The dependency sequence shortens.
- **Consequence of rejection:** R-04 remains an authorization blocker; the professor
  permission is not treated as sufficient; a written institutional instrument is required.
- **Consequence of partial:** the institutional aspect is resolved but the custody controls
  are strengthened (e.g., two custodians instead of one).

### F.3 — Approve the G4 correction (§D.2)

- **Consequence of approval:** documents are corrected to distinguish execution from claim;
  G5 can proceed independently of G4.
- **Consequence of rejection:** the ambiguity remains; some documents continue to imply G4
  blocks G5 execution, which is incorrect.
- **Note:** this is a documentation correction, not a gate change. G4 remains FAIL; Wave 4
  remains BLOCKED regardless.

### F.4 — Approve the frame-floor choice (OD-D14-1/2)

- **Consequence of ≥ 3 (OD-D14-1):** full pool (316) eligible; bowl 10, zero margin.
- **Consequence of ≥ 6 (OD-D14-2 as primary):** 194 eligible; bowl 9, D-14 reopen clause
  fires immediately.
- **Consequence of a different floor:** must be justified; floors 4/5 have no derivation;
  floors 8/10 are role-construction thresholds, not AP50 rules.

### F.5 — Approve the many-view decision (OD-D14-3)

- **Consequence of exclusion (proposed):** pool stays 316; reserve documented.
- **Consequence of admission:** one sequence per category added (326 total); bowl 11;
  protocol mixing; still no audit margin for bowl.

### F.6 — Approve the stop condition (OD-D14-6)

- **Consequence of approval:** the study may end with an MDE report. This is honest.
- **Consequence of rejection:** the study must find another way to achieve power (uCO3D,
  fewer categories, or a different estimand), each of which is a separate decision.

### F.7 — Custodian appointment

- **Not an owner decision in the D-14 sense, but a prerequisite.** The custodian must be
  named before H-1 (reservation). Without a custodian, the holdout cannot be reserved,
  audited, or sealed, regardless of D-14 approval.

### F.8 — Threshold freeze (H-2a)

- **Separate from this amendment.** The near-duplicate thresholds (pHash, DINOv2, ORB) are
  provisional and frozen by an owner record after calibration on known pairs. This amendment
  does not change them.

---

## Boundaries observed

No G5 execution; no holdout reserved, sealed, or opened; no confirmatory label or mask read;
no model trained; no calibration fitted; no threshold, estimand, owner decision, or gate status
changed; no uCO3D introduced; no acquisition; no institutional request filed; no Git commit.
Counts are nominal metadata capacity and are labelled as such throughout. G4 remains FAIL;
U-01 remains OPEN; Wave 4 remains BLOCKED; ADR-016 remains PROPOSED. All 16 ambitions remain
committed.

## Provenance

- `G5_D14_SOURCE_INDEPENDENCE_ASSESSMENT.md` (D-14 assessment, unamended wording).
- `G5_HOLDOUT_FEASIBILITY_REPORT.md` (feasibility, thresholds, capacity).
- `G5_HOLDOUT_RESERVATION_DRAFT.md` (H-0 rule, pool).
- `G5_NEAR_DUPLICATE_AUDIT_SPEC.md` (H-2 procedure).
- `G5_CRITICAL_PATH_RECONCILIATION.md` §6, §10, §11, §14 (dependency, G4 correction).
- `G5_OWNER_DECISION_RECORD_2026-11-28.md` (S-01…S-11, R-01…R-04).
- `G5_OWNER_DECISION_PACKAGE.md` §2.6, §3, §4 (R-04, source, power).
- `rhan_atlas/data/holdout_pool.py` (H-0 implementation, 35 tests).
- `rhan_atlas/evaluation/power.py` (power arithmetic, non-normative).
- `G5_AUTHORIZATION_REGISTRY.json` (zero records, fail-closed).
- No commit. No status changed by this document.
---

## Addendum 2026-11-29 — corrected H-2, bootstrap power, category minimums, H-0 selection rule

**Status updated 2026-11-29:** OD-D14-1 … OD-D14-6 are **OWNER-APPROVED** (§B); this addendum
records technical corrections that support them. **H-0 remains unfrozen.** No threshold, margin,
estimand or category set is changed by the approval.

### H-2 near-duplicate blocking (corrected)
pHash is **63 bits**, not 64 (DC excluded). Blocking uses **nine 7-bit bands** (9 × 7 = 63),
guaranteeing recall for Hamming distance ≤ 8 by the pigeonhole principle; the previous 4 × 16-bit
design guaranteed only ≤ 3 and could silently drop pairs in the 4–8 review band. pHash roles:
confirm ≤ 4, review 5–8, clear ≥ 9; review-band pairs are not auto-excluded without geometric
confirmation in stage C. Cosine uses the same role split (confirm ≥ 0.95, review 0.90–0.95,
clear < 0.90). Full spec: `G5_NEAR_DUPLICATE_AUDIT_SPEC.md` (sections 3, 6, 7); primitives and
adversarial tests in `rhan_atlas/audit/near_duplicate.py` and
`tests/test_rhan_atlas_g5_near_duplicate_blocking.py` (22 passed).

### Bootstrap power simulation (replaces normal-approximation planning)
Planning uses the **S-02 category-balanced estimator** and the **S-09 bootstrap**. The design effect
is fixed at 1.0 because category stratification is the design, not clustering. The normal
approximation is reported for comparison but is **not** claimed as an upper bound. Results:
`RHAN-ATLAS/14_VALIDATION/G5_D14_POWER_SIMULATION_RESULTS.md`; primitives in
`rhan_atlas/evaluation/power_simulation.py`; tests in `tests/test_rhan_atlas_g5_power_simulation.py`.

### Per-category minimum (defensible rule)
Derived from bootstrap support rather than a fixed count: n = 1 yields no within-category
uncertainty; n ≥ 3–4 is defensible. The bowl's 10/9 sequences per category (after the
near-duplicate audit) are above this floor; no reallocation is forced by the minimum. Allocation
across categories follows the bootstrap support curve reported in the simulation results.

### H-0 selection rule (revised, still proposed not frozen)
Random-ranked, deterministic selection is proposed as the alternative to canonical-ID-first-n:
`select_evaluation_subset_random` in `rhan_atlas/data/holdout_pool.py`, using a frozen seed/salt
(SHA-256 of `seed || salt || sequence_id`), category-stratified, with per-category n and a
manifest-recorded `selection_sha256`. The canonical-ID-first-n rule remains current until owner
approval. Tests: `tests/test_rhan_atlas_g5_holdout_pool.py`.

### R-01 / R-02 / R-03 classification
Institutional authorization for R-01/R-02/R-03 is covered by the professor permission; only
genuine licensing, annotation, storage, compute and custody requirements remain. R-04 keeps its
custody controls. See `G5_CRITICAL_PATH_RECONCILIATION.md` addendum 2026-11-29.

### D-11 conditionality
D-11 (uCO3D) remains conditional on switching to uCO3D and is not requested otherwise. G5
execution is independent of G4; only the claim of a G5 PASS depends on G4.
