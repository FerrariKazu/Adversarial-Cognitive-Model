# ADR-016 Amendment 001 — Co-Primary Comparators (Option B)

**Status:** OWNER-APPROVED AMENDMENT · **Date:** 2026-12-01
**Amendment ID:** ADR-016-AMD-001
**Amends:** `ADR_016_G5_SCOPE_RECONCILIATION.md` §D-2 (primary comparator designation) and
`g5-eval-v2` §3.8 (comparator contract). Refines, does not replace, ADR-016.
**Authority class:** Architecture (normative scope; does not change FL-RBPF or runtime contracts)
**Evidence status:** Specification-only; no model trained, no comparator frozen, no data acquired,
no holdout opened, no G5 run.
**Owner:** FerrariKazu (project owner)
**Supersedes:** nothing. **Preserves:** original ADR-016 text and history, prior-only comparator.
**Related:** `14_VALIDATION/G5_COMPARATOR_AUDIT.md`,
`14_VALIDATION/G5_COMPARATOR_DEV_BENCHMARK.md`,
`14_VALIDATION/G5_COMPARATOR_SPECIFICATION_OPTION_B.md`,
`14_VALIDATION/G5_OWNER_DECISION_RECORD_2026-12-01.md`.

---

## 1. Why this amendment

ADR-016 §D-2 designated the **prior-only detector** as the sole primary comparator for the
G5-v1 baseline-relative detection gate, with an optional untrained detector as a non-gating
negative control. That designation is ADR-conformant and remains scientifically useful as a
deterministic, reproducible lower-bound reference.

The comparator audit (`G5_COMPARATOR_AUDIT.md`) and the development benchmark
(`G5_COMPARATOR_DEV_BENCHMARK.md`) established two facts that the owner weighed:

1. The prior-only comparator cannot localize: its boxes are a fixed 8×8 tile grid and its scores
   do not depend on the image. Its AP50 is a property of the ground-truth box distribution, not
   of localization ability. Beating it by +0.10 demonstrates only that the candidate is better
   than a constant prior.
2. A training-free, image-conditioned reference exists and is substantially stronger on the
   development population: the DINOv2 prototype flexible detector reached AP50 0.164
   [0.098, 0.237] versus 0.000 for the fixed-tile prior-only comparator and 0.027 for the
   flexible patch-energy variant. The patch-energy detector is inadequate (0.000 fixed; 0.027
   flexible) and is not selected.

On 2026-12-01 the owner selected **Option B**: both the prior-only detector and the DINOv2
prototype flexible detector become **co-primary** comparators, and RHAN must outperform both.
This amendment records that decision. It does not select or train a comparator by itself; it
changes the approved comparator arrangement and the compound acceptance rule.

---

## 2. Co-primary comparators (exact)

### 2.1 Co-primary A — ADR-016 prior-only detector

Unchanged from ADR-016 §D-2a. Definition:

- Predicts from training-set statistics only: a fixed box at the marginal location/scale and a
  constant objectness prior. **No learned image features.**
- Implementation: `rhan_atlas/evaluation/prior_only.py`, algorithm id `rhan-prior-only-detector/v1`,
  implementation SHA-256 `594efbd2…c2a0ec` (full hash recorded in the preregistration).
- Exactly 64 candidates per frame, canonical slot order, deterministic, identical for every frame
  of a sequence.
- Outputs: box coordinates, objectness score, category (manifest's authoritative sequence
  assignment), sequence/frame identity, `candidate_id`.
- Preprocessing: none — no image is read.
- Matching: delegated to the frozen evaluator (IoU ≥ 0.50, one-to-one, same category, per D-0a).
- Evaluation configuration: no threshold, no NMS, all 64 candidates, all-point AP (S-01).
- Training: none. Deterministic, reproducible, independent of training stochasticity.

### 2.2 Co-primary B — DINOv2 prototype flexible detector

Image-conditioned, training-free reference. Specification:

- **Backbone:** frozen DINOv2 ViT-B/14, verified checkpoint SHA-256
  `0b8b82f8…8c73` (full hash recorded in the preregistration). No backbone training.
- **Feature extraction:** patch tokens from the frozen backbone for the frame; unit-normalized.
- **Prototype construction (training data only):** per-category mean of unit tile features whose
  centres fall inside training-partition ground-truth boxes, then L2-normalized. Derived from
  the development **train partition only** (76 frames currently; final population subject to
  authorization). No prototype is derived from validation, pilot or holdout data.
- **Proposal generation (flexible):** 12×12 positions × 3 scales with greedy NMS to exactly 64
  proposals per frame. Score for each proposal is cosine similarity between the mean unit tile
  feature in the proposal box and the category prototype.
- **Output:** exactly 64 candidates per frame, scores in (0, 1], no NMS beyond the 64, box
  coordinates, objectness score, category (manifest's authoritative sequence assignment),
  sequence/frame identity, `candidate_id`.
- **Training:** none. No calibration, tuning or selection using pilot or holdout outcomes.
- **Calibration:** none for the comparator (it is a reference, not a calibrated model); any
  reported comparator calibration is descriptive only.

### 2.3 Patch-energy detector (not selected)

The patch-energy detector (`rhan-prior-grid-image-conditioned/v0-proposed`, mean L2 norm of patch
tokens min-max normalized within frame) is **not** a co-primary comparator. It may remain a
reported diagnostic if useful. It must not replace either co-primary comparator. Substituting
another visual baseline requires a new owner decision.

---

## 3. Compound acceptance criterion

RHAN must outperform **both** co-primary comparators. For each comparator independently, compute
the paired difference in the frozen S-02 category-balanced macro AP50:

- Δ₁ = AP50_RHAN − AP50_prior-only
- Δ₂ = AP50_RHAN − AP50_DINOv2-prototype

Both comparisons must satisfy the frozen S-09 superiority requirement:

> **LCB95(Δ₁) > +0.10 AND LCB95(Δ₂) > +0.10.**

Failure against either comparator means the compound confirmatory criterion is **not** satisfied.
The two deltas are **not** pooled into a single statistic, averaged, or combined by any other
rule. Each is reported with its own paired sequence-level bootstrap confidence interval.

### 3.1 Frozen quantities (unchanged by this amendment)

| Quantity | Value | Status |
|---|---|---|
| Margin M | +0.10 AP50 (absolute) | frozen (D-02) |
| Alpha | 0.05, one-sided (Rule A) | frozen (S-09) |
| Power target | 0.80 | frozen (S-10) |
| Category set | 10 categories (all retained; bowl retained) | frozen (OD-D14-4) |
| Estimand | S-02 category-balanced macro of per-sequence AP50 | frozen |
| AP integration | all-point (S-01) | frozen |
| Bootstrap | 1,000 paired sequence-level resamples, percentile, fixed seed | frozen (S-09) |
| Margin / alpha / power / category set / estimand | unchanged by this amendment | — |

No threshold, margin, alpha, power target, category or estimand is relaxed by this amendment.

---

## 4. Intersection-union testing interpretation (compound rule)

The compound rule "pass only if LCB95(Δ₁) > M AND LCB95(Δ₂) > M" is an **intersection-union
test (IUT)** over two component hypotheses:

- H₀₁: Δ₁ ≤ M  (RHAN does not beat prior-only by more than M)
- H₀₂: Δ₂ ≤ M  (RHAN does not beat DINOv2 prototype by more than M)

Overall H₀ = H₀₁ ∪ H₀₂ (union); overall H₁ = H₁₁ ∩ H₁₂ (intersection).

**Type-I error control.** Under the IUT, the overall null is rejected only when *both* component
nulls are rejected. The maximum Type-I error under the overall null occurs when one component is
at its boundary and the other is true (or both at boundary). Testing **each component at the
existing one-sided α = 0.05** controls the family-wise Type-I error at α for the intersection
decision **without dividing α by two**, because the IUT rejection region is the intersection of
the two component rejection regions and the size of the intersection under the least-favourable
configuration is bounded by α. Alpha is therefore **not** divided by two. This is stated as an
analytical property of the IUT; it is not a post-hoc relaxation.

**Joint power.** Power for the compound decision is P(reject both H₀₁ and H₀₂) = P(reject H₀₁) ×
P(reject H₀₂ | reject H₀₁). The two paired comparisons share the same sequences and the same
RHAN arm, so Δ₁ and Δ₂ are positively correlated. Joint power is therefore **not** the product
of marginal powers; it depends on the correlation ρ(Δ₁, Δ₂). Plausible ρ values (0.3, 0.5, 0.7,
0.9) must be simulated using the actual S-02/S-09 aggregation and the small-category bootstrap
concerns (bowl n = 7 holdout sequences; per-category n floors). The simulation must report joint
power and the achievable MDE under each ρ. **No claim of adequate power is made without that
evidence.** If joint power is inadequate, the response is to report the achievable MDE or obtain
a separately authorized source — not to reduce α, the margin, the category set, or the many-view
exclusion (OD-D14-6 stop condition).

**Assessable now vs. requires trained-model pilot:**

- Assessable now (analytical/design): IUT size control at α; correlation structure of the two
  paired deltas as a function of shared sequences/arm; small-category bootstrap liberality and
  coverage floors (bowl).
- Requires trained-model pilot: marginal power for each component, joint power under ρ, MDE,
  per-category variance of Δ₁ and Δ₂, correlation estimate. These require trained RHAN and
  comparator outputs on development data. Until then, power is unresolved (S-10) and no sample
  size is frozen.

---

## 5. Comparator implementation and freezing

### 5.1 Provenance requirements (DINOv2 prototype)

The following must be audited and recorded before the prototype is frozen as a comparator. Status
as of this amendment: **to be verified** (no implementation freeze yet).

| Item | Requirement | Status |
|---|---|---|
| Exact feature-extraction procedure | Frozen backbone, patch-token extraction, unit normalization, recorded | to verify |
| Prototype construction from training data only | Per-category mean unit tile inside train-partition GT boxes; no validation/pilot/holdout leakage | to verify |
| Flexible proposal generation | 12×12 × 3 scales, greedy NMS to 64; deterministic slot order | to verify |
| Fixed proposal count of 64 | Exactly 64 per frame; contract-checked (S-05) | to verify |
| No calibration / tuning / selection using pilot or holdout outcomes | Training-free; no fitting on outcomes | to verify (by construction) |
| Complete configuration, source, checkpoint and artifact provenance | Config hash, source hash, backbone checkpoint hash, prototype artifact hash | to bind when authorized |

### 5.2 Binding by content hash

The final comparator artifact hashes can be bound **once the development dataset and training
population are authorized and frozen**. Until then, the implementation is specified but not
frozen. The preregistration must record, for each co-primary comparator:

1. Algorithm / implementation id and code hash.
2. Checkpoint hash (prior-only: n/a — deterministic algorithm spec; DINOv2 prototype: backbone
   checkpoint hash).
3. Exact outputs (box, score, category, sequence/frame identity, `candidate_id`).
4. Preprocessing version (`preprocess-v1-518-rgb-imagenet` for the image-conditioned arm;
   none for prior-only).
5. Matching procedure (IoU 0.50, one-to-one, same category, per D-0a).
6. Evaluation configuration (no threshold, no NMS, all 64 candidates, all-point AP).
7. Derived artifact hashes (prototype vectors) for the DINOv2 prototype arm.

### 5.3 Shared-backbone limitation (disclosed)

If the RHAN candidate also uses DINOv2 ViT-B/14, the two arms share encoder weights. That
shared-backbone dependence weakens the independence of the comparison: a shared failure mode in
the encoder affects both arms. This amendment **does not** resolve that trade-off. It requires
the limitation to be recorded in the preregistration and in the final report. Mitigations
(independent encoder for the prototype, or a classical proposal generator) require a new owner
decision and are not adopted here. The patch-energy detector, if reported as a diagnostic, shares
the same backbone and the same caveat.

---

## 6. How both paired analyses enter the confirmatory report

1. Each co-primary comparison is a **separate paired sequence-level analysis** on the identical
   sealed population and identical per-sequence pairing (S-05, S-08 population rule, S-11 frame
   manifest).
2. Each reports its own Δ, its own 95% percentile bootstrap CI (1,000 resamples, fixed seed), and
   its own LCB95, under the S-02 category-balanced estimand.
3. The report states the compound rule explicitly and the pass/fail outcome for each comparator
   and for the compound.
4. The report discloses the shared-backbone limitation (§5.3) and the training-free nature of
   the prototype.
5. The report does not pool, average or otherwise combine Δ₁ and Δ₂.
6. Diagnostics (patch-energy, flexible-vs-fixed contrasts, per-category AP50, pooled/frame-macro/
   sequence-mean) are reported separately and never substitute for the gate statistics.
7. The IUT interpretation (§4) and the joint-power evidence (or its absence) are reported.

---

## 7. What this amendment does not do

- Does not select or train a comparator beyond the owner's stated arrangement; the prototype is
  training-free by construction and no training is authorized by this amendment.
- Does not authorize expanded development-data acquisition, actual RHAN or comparator training,
  validation calibration, H-7 preregistration, H-8 holdout opening, holdout plaintext access, or
  confirmatory G5 evaluation.
- Does not change ADR-016 D-01, D-10, D-11 or D-14 authorization status; does not grant D-10
  training authorization (already separately recorded where applicable) or R-01/R-02 operational
  transcription.
- Does not change G4 status (FAIL, unchanged), U-01 (OPEN), or the holdout custody controls.
- Does not relax any threshold, margin, alpha, power target, category set or estimand.
- Does not admit excluded many-view sequences (OD-D14-3).
- Does not manufacture observations or alter counts.

---

## 8. Decision registry entry

| Field | Value |
|---|---|
| Decision | Option B selected: ADR-016 prior-only and DINOv2 prototype flexible as co-primary comparators |
| Approver | FerrariKazu (project owner) |
| Role | Project Owner |
| Date (UTC) | 2026-12-01 |
| Scope | Exactly as stated in the owner decision memo of 2026-12-01 (co-primary comparators; compound acceptance LCB95(Δ₁)>+0.10 AND LCB95(Δ₂)>+0.10; patch-energy diagnostic only; ADR-016 amendment; IUT analysis; dev-data expansion preparation; execution boundaries) |
| Authorized by this amendment | Option B comparator arrangement; ADR-016 amendment; updated comparator specification and statistical protocol; preparation of the development-data expansion authorization package |
| Not authorized | Expanded development-data acquisition; actual RHAN or comparator training; validation calibration; H-7 preregistration; H-8 holdout opening; holdout plaintext access; confirmatory G5 evaluation |
| Evidence reference | `14_VALIDATION/G5_OWNER_DECISION_RECORD_2026-12-01.md` (this record) |

No signatures or approvals from other parties are recorded or invented. Custodian involvement is
not required for this decision and none is claimed.

---

## 9. Provenance

- `16_ARCHITECTURE_DECISIONS/ADR_016_G5_SCOPE_RECONCILIATION.md` §D-2, §D-2a.
- `14_VALIDATION/G5_COMPARATOR_AUDIT.md` (Option A/B definitions, recommendation).
- `14_VALIDATION/G5_COMPARATOR_DEV_BENCHMARK.md` and `.json` (development results).
- `14_VALIDATION/G5_OWNER_DECISION_RECORD_2026-12-01.md`.
- `14_VALIDATION/G5_DECISION_PACKAGE_2026-12-01.md` (prior decision package, Option B recommended).
- No commit. No status of ADR-016's pending authorization decisions changed except as recorded.