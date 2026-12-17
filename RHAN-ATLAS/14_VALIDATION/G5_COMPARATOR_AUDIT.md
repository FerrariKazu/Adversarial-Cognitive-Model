# G5 Comparator Audit — Prior-Only Primary and a Proposed Image-Conditioned Reference

**Status:** AUDIT + PROPOSAL · **NO COMPARATOR CHANGED** · **NO MODEL TRAINED** ·
**NOTHING FROZEN** · **G5 NOT RUN**
**Date:** 2026-11-29
**Scope:** ADR-016 §D-2, `g5-eval-v2` §3.8, S-05 (64-query contract).
**Implementation audited:** `rhan_atlas/evaluation/prior_only.py`
(`rhan-prior-only-detector/v1`, SHA-256 `594efbd2…c2a0ec`), 6 tests.
**Proposal added:** `rhan_atlas/evaluation/image_conditioned_prior.py`
(`rhan-prior-grid-image-conditioned/v0-proposed`), 4 tests. **Not approved, not primary,
not wired into the evaluator.**

---

## 1. What ADR-016 actually designates

ADR-016 §D-2 defines two distinct baselines and designates one:

| Baseline | Definition | ADR-016 role |
|---|---|---|
| **Prior-only detector** | fixed box at marginal location/scale + constant objectness prior; **no learned image features** | **primary comparator** |
| Untrained detector | frozen backbone, randomly initialized head; image-conditioned but arbitrary | optional negative control, non-gating |

The ADR's stated rationale for the designation is determinism, reproducibility,
independence from training stochasticity, and fidelity to the source target's
"prior-only reference" wording. `g5-eval-v2` §3.8 transcribes that designation.

**Verdict on conformance: PASS.** The implemented comparator is exactly the
designated object: an 8×8 normalized tile grid, fixed score `1 − slot/128`,
manifest category, no pixels, exactly 64 candidates per frame. It satisfies every
ADR-016 §D-2 required field:

| Required field | Implemented |
|---|---|
| (i) algorithm + code hash | deterministic spec + `implementation_sha256()` |
| (ii) exact outputs | box, score, category, sequence/frame identity, `candidate_id` |
| (iii) preprocessing | none — no image is read |
| (iv) matching procedure | delegated to the frozen evaluator (IoU 0.50, one-to-one, same category) |
| (v) evaluation configuration | no threshold, no NMS, all 64 candidates, all-point AP |

S-05 compatibility: **PASS** — 64 candidates per frame, deterministic, identical
for every frame of a sequence, so the paired population is identical to the
candidate's.

## 2. Is it scientifically adequate as the *primary* comparator for a localization claim?

**No — not by itself.** It is ADR-conformant, but conformance and adequacy are
different questions.

1. **It cannot localize.** Its boxes are a fixed grid and its scores do not depend
   on the image. Its AP50 is a property of the ground-truth box distribution and
   the evaluator, not of any localization ability. Beating it demonstrates that the
   candidate is better than a constant prior; it does not demonstrate that the
   candidate localizes.
2. **The margin is measured against a floor.** M = +0.10 over a constant prior is a
   weak evidential bar. A candidate that emits plausible boxes can clear it while
   still localizing poorly. The claim "AP50 exceeds a prior-only reference by 0.10"
   is true but narrow; it is not "the model localizes objects".
3. **It is still the right *designated* baseline.** ADR-016 chose it deliberately,
   the source target names it, and it is the only comparator that is exactly
   reproducible and immune to training variance. Replacing it silently would
   change an approved decision and weaken reproducibility.

**Classification:** the prior-only comparator is a **lower-bound diagnostic and the
ADR-designated primary reference**, not a credible image-conditioned competitor.
Both statements must appear in the preregistration and the final report.

## 3. What a credible comparator needs

A localization claim needs a reference that *looks at the image* and is independent
of the candidate's training. It must still satisfy the S-05 contract (exactly 64
candidates per frame, same fields, same frame identity, no threshold/NMS).

Two options were considered:

| Option | Image-conditioned | Training | Extra dependency | Verdict |
|---|---|---|---|---|
| Classical class-agnostic proposals (selective search / superpixels) | yes | none | OpenCV/scikit-image + tuning | credible, but adds a dependency and tuned hyperparameters |
| **Frozen-encoder patch-energy proposal grid** | yes | none | the already-verified DINOv2 ViT-B/14 checkpoint | **proposed** |

### 3.1 Proposed: frozen-encoder patch-energy proposal grid

`rhan_atlas/evaluation/image_conditioned_prior.py`:

1. Frozen DINOv2 ViT-B/14 (verified SHA-256) produces patch tokens for the frame.
2. A fixed 8×8 tile grid gives 64 boxes.
3. Each tile scores the **mean L2 norm** of the patch tokens whose centres fall in
   it, min-max normalized within the frame to `(0, 1]`. Object-like, high-energy
   regions rank above flat background.
4. Category is the manifest's authoritative sequence assignment.
5. Exactly 64 candidates per frame, canonical slot order, deterministic.

No training, no fitting, no threshold, no NMS. It is a weak but genuinely
image-conditioned saliency reference — a stronger floor than a constant prior.

**Stated limitation (important):** patch-token energy is a crude saliency proxy,
not a detector. If the RHAN candidate also uses DINOv2 ViT-B/14, the two arms share
encoder weights; that shared-backbone dependence must be recorded and weakens the
independence of the comparison. An independent encoder or a classical proposal
generator would avoid it, at the cost of a new dependency. This proposal does not
claim to resolve that trade-off.

**Verification:** 4 tests (`tests/test_rhan_atlas_g5_image_conditioned_prior.py`):
64-per-frame count and determinism; image dependence and hot-region ranking;
fail-closed on missing/non-finite/zero-energy/non-square tokens; stable
implementation hash. These are conformance tests, not evidence of localization
quality.

## 4. Recommendation to the owner (no change made)

Two admissible designs. Neither is implemented as a change to the gate.

**Option A (recommended, smallest change).** Keep the prior-only detector as the
ADR-designated **primary** comparator and the gate reference. **Add** the
image-conditioned proposal grid as a **mandatory reported diagnostic** on the same
population, alongside pooled / frame-macro / sequence-mean diagnostics. The pass
rule is unchanged. The report states plainly that the gate is against a prior and
that the image-conditioned comparison is diagnostic. This requires no ADR-016
amendment and no margin change.

**Option B (stronger claim, larger change).** Make the image-conditioned proposal
grid a **co-primary** comparator and require the candidate to beat **both**
references by the same margin. This is a stricter, compound acceptance rule: it
changes the approved comparator and the gate, so it needs an ADR-016 amendment, a
new owner decision, and a preregistration that binds both comparator hashes and
both paired analyses. It should not be adopted by default.

Either option requires the owner's decision. Until then the prior-only comparator
remains primary, the proposal remains non-normative, and no model is trained.

## 5. Exact prerequisites before either comparator is evaluated

1. Owner decision on Option A or B (and, for B, an ADR-016 amendment).
2. The comparator implementation hash frozen in the preregistration.
3. The candidate and comparator evaluated on the identical sealed population and
   identical per-sequence pairing (S-05, S-08 population rule).
4. If the image-conditioned grid is used, the frozen DINOv2 checkpoint hash and
   preprocessing recorded, and the shared-backbone limitation disclosed.
5. No training of the comparator; the proposal is training-free by construction.

## 6. What this audit did not do

No comparator was swapped, retrained or wired into the evaluator; no threshold,
margin, estimand or category set changed; no candidate or comparator was trained;
no holdout data was touched. G5 remains **NOT RUN**.

## Provenance

- `16_ARCHITECTURE_DECISIONS/ADR_016_G5_SCOPE_RECONCILIATION.md` §D-2.
- `14_VALIDATION/G5_EVALUATION_CONTRACT_V2_NORMATIVE.md` §3.8, §3.5.
- `rhan_atlas/evaluation/prior_only.py`; `tests/test_rhan_atlas_g5_prior_only.py`.
- `rhan_atlas/evaluation/image_conditioned_prior.py`;
  `tests/test_rhan_atlas_g5_image_conditioned_prior.py`.
- No commit.
