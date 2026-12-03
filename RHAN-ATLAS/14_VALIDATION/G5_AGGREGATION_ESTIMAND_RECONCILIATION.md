# G5 Aggregation and Estimand Reconciliation

**Status:** **RECOMMENDATION ONLY — NOT FROZEN** · **SYNTHETIC FIXTURES, NOT BENCHMARK EVIDENCE** ·
**G5 NOT RUN** · **ADR-016 PROPOSED** · **`g5-eval-v2` DRAFT**
**Date:** 2026-11-27
**Reference implementation:** `rhan_atlas/evaluation/aggregation.py` (non-normative)
**Tests:** `tests/test_rhan_atlas_g5_aggregation_reconciliation.py` (11)

The Stage 2 decision package measured a 0.198 AP50 spread between pooled and sequence-mean
aggregation on a synthetic population — 2× the 0.10 margin. This document reconstructs the
aggregation choice from first principles with two independently hand-checkable fixtures, shows a case
where the choice flips PASS/FAIL at an identical margin, and restates the recommendation with its
estimand. **No fixture here is evidence about any model or dataset.**

---

## 1. The four candidate statistics

Let a *unit* be a sequence, a frame, or a box. The candidates differ only in what gets one vote.

| Name | Computation | Unit that gets one vote | Estimand |
|---|---|---|---|
| `pooled_ap50` | one PR curve over every box, ranked globally | each **box** | ranking quality over the pooled box population |
| `frame_macro_ap50` | AP50 per frame, unweighted mean over frames with GT | each **frame** | AP50 of an average frame |
| `sequence_mean_ap50` | AP50 per sequence (frames pooled within), unweighted mean | each **sequence** | AP50 of an average video |
| `category_balanced_sequence_ap50` | per-sequence AP50, mean within category, unweighted mean over categories | each **category**, then each **sequence** | expected AP50 for a uniformly drawn category and a uniformly drawn sequence of it |

All four use the frozen evaluator's `ap_all_point` at IoU 0.50 with `tie_mode="group"`. A sequence
or category counts only if it has ground truth; an empty population returns 0.0.

## 2. Fixture A — unequal lengths and unequal category size

**Population**

| Category | Sequence | Frames | GT | Predictions |
|---|---|---:|---:|---|
| cup | A | 2 | 2 (one per frame) | frame a1: TP at 0.90; frame a2: FP at 0.80 (no overlap) |
| cup | B | 8 | 16 (2 per frame) | 16 TP, scores 0.95 → 0.88 |
| bowl | C | 1 | 10 (one frame) | 10 TP, scores 0.90 → 0.81 |

**Per-sequence AP50 (measured):** A = 0.5, B = 1.0, C = 1.0.
Sequence A retrieves one of its two GT and adds a false positive: precision at the single recall
point is 1.0, and the second GT is never retrieved, so the area is 0.5.

**Arithmetic**

- Pooled: 28 GT, 27 retrieved. One FP enters the global ranking, so the curve is 27/28 = **0.964286**.
- Frame macro: 11 frames with GT. Frame a1 = 1.0, frame a2 = 0.0, frames b1…b8 = 1.0, frame c0 =
  1.0 → (1 + 0 + 8 + 1)/11 = 10/11 = **0.909091**.
- Sequence mean: (0.5 + 1.0 + 1.0)/3 = 5/6 = **0.833333**.
- Category-balanced: cup mean = (0.5 + 1.0)/2 = 0.75; bowl mean = 1.0; mean of category means =
  **0.875000**.

**Spread: 27/28 − 5/6 = 11/84 = 0.130952.**

**What each number is telling you**

- Pooled is 0.964 because 26 of the 27 retrieved boxes sit in the long, easy sequence B and the
  10-box frame C. A single failure in a 2-frame sequence barely moves a 28-box curve.
- Sequence mean is 0.833 because A's 0.5 is one of only three votes. The failure now matters.
- Frame macro (0.909) sits between them and, in this fixture, *above* the sequence mean: frames are
  weighted by how many frames a sequence has, so B contributes 8 votes and A contributes 2. Frame
  macro does not fix length weighting; it moves it from boxes to frames.
- Category-balanced (0.875) is *above* sequence mean here because cup holds 2 of the 3 sequences
  and cup's mean (0.75) is above A's 0.5. The two imbalances — 2 sequences vs 1, and 18 GT vs 10 —
  pull in opposite directions. That is exactly why the four statistics cannot be treated as
  interchangeable: each answers a different question, and neither pooled nor plain sequence mean
  isolates the category-composition effect.

## 3. Fixture B — the aggregation decides PASS/FAIL

**Population:** 6 categories, one sequence each.

| Category | GT | Candidate (5 TP) | Comparator (3 TP + 2 FP) |
|---|---:|---|---|
| apple | 5 | all 5 at 0.90…0.86 | 3 at 0.90…0.88, plus 2 non-overlapping FP at 0.50/0.49 |
| bottle, bowl, cake, cup, vase | 1 each | 1 TP each | 1 TP each |

**Per-category AP50:** apple candidate 1.0, comparator 0.6; the other five 1.0 for both.

**Scores**

| Aggregation | Candidate | Comparator | Δ |
|---|---:|---:|---:|
| pooled | 1.0000 | 0.8000 | **0.2000** |
| frame macro | 1.0000 | 0.8000 | **0.2000** |
| sequence mean | 1.0000 | 0.9333 | **0.0667** |
| category-balanced | 1.0000 | 0.9333 | **0.0667** |

Comparator pooled = 8 TP / 10 boxes-equivalent curve = 0.8. Comparator sequence mean = sequence
mean = category-balanced = (0.6 + 5×1.0)/6 = 14/15 = 0.9333, because each category has exactly one
sequence.

**At margin M = 0.15 (rule A, strict `>`):**

| Aggregation | Outcome |
|---|---|
| pooled | **PASS** (0.200 > 0.15) |
| frame macro | **PASS** |
| sequence mean | **FAIL** (0.0667 < 0.15) |
| category-balanced | **FAIL** |

Same predictions, same ground truth, same margin: the aggregation convention alone decides the gate.
This is the concrete version of the Stage 2 spread and the reason the estimand must be fixed in the
preregistration before any run.

## 4. Relationship to the Stage 2 measurement (including a correction)

The Stage 2 fixture (`G5_V2_EVALUATION_SEMANTICS_DECISIONS.md` §2) reported:

| Statistic | Value |
|---|---:|
| Pooled category-macro AP (current `ap50`) | 0.4633 |
| Mean over sequences (GT-free excluded) | 0.6612 |
| Category-balanced macro of per-sequence means | 0.5403 |
| Micro/global pooled AP | 0.6009 |

The **0.198 spread is pooled-vs-sequence-mean** (0.6612 − 0.4633 = 0.1979), not
pooled-vs-category-balanced. Pooled-vs-category-balanced on that fixture is 0.0770
(0.5403 − 0.4633). The earlier summary of this finding conflated the two; the figures above are the
recorded ones.

Two things follow. First, the ambiguity is larger than the 0.198 headline suggests in one direction
and smaller in another, but in every pairing the spread is a substantial fraction of the 0.10 margin.
Second, the **sign flips between fixtures**: in Fixture A micro-pooled sits *above* the sequence mean
(0.964 vs 0.833), because the long easy sequence dominates the box pool; in the Stage 2 population
pooled category-macro sits *below* it (0.4633 vs 0.6612), because weak categories with many boxes
dominate their own curves; in Fixture B, pooled (0.800) is *below* sequence mean (0.9333) for the
comparator, because its false positives are few boxes in a small population. Which statistic looks
"optimistic" is a property of the population, not of the statistic — the strongest argument for
fixing the estimand in advance.

Fixture A is a fully derivable instance of the weighting mechanism (spread 0.131). Fixture B adds
what Stage 2 did not: a margin at which the choice flips the decision. All three are synthetic; none
is evidence about CO3D, RHAN, or any candidate model.

## 5. Recommendation

**Primary gate statistic:** `category_balanced_sequence_ap50`.

**Estimand, stated precisely:** the expected AP50 for a category drawn uniformly from the ten
evaluated categories and a sequence drawn uniformly from that category's evaluated sequences, at IoU
0.50, under the frozen matching and tie conventions. It answers "does the detector work across the
object categories the study claims to cover, weighting each category and each video equally?" — which
is the claim the thesis makes.

**Why not the others as primary:**

- `pooled_ap50` is composition-weighted. With 30 sequences/category it would be dominated by the
  bucket with the most boxes, and a category-specific regression could disappear inside it. It also
  lets one sequence's score calibration change another sequence's rank. Report it as a diagnostic
  because reviewers expect it.
- `frame_macro_ap50` re-introduces length weighting at the frame level and gives a single-object
  frame the same vote as a ten-object frame. Diagnostic.
- `sequence_mean_ap50` equalises videos but not categories; with unequal sequence counts per
  category it silently re-weights the study's categories. Diagnostic.

**Statistical consequence (why this is not cosmetic):** every sequence contributes exactly one AP50
per category, so a **paired sequence-level bootstrap** — resample sequences within category, both
arms on the same resample — has a clean unit and respects the pairing. Pooled AP has no such unit:
resampling boxes across sequences breaks the ranking structure and understates variance.

**Acceptance rule:** pass only if the paired Δ of the **primary** statistic exceeds the margin
(strict `>`, no tolerance band). The other three are reported with their own Δ, not used to pass.

## 6. Open points for the owner (S-02 and this document)

1. **Ratify S-02 as worded**, including "pooled AP is not the gate statistic".
2. **Fix the category set at ten** (or the D-01 banana-admitted eleven) *before* the freeze. If a
   category's holdout pool falls below the minimum, the response is a recorded decision to drop the
   category from the estimand — made before opening, never after seeing its AP50.
3. **State the AP convention explicitly** in `g5-eval-v2` (all-point area, no interpolation
   extension, `tie_mode="group"`). Fixture values depend on it; a different convention is a different
   gate.
4. **State that categories with zero GT in the holdout are excluded** and that this exclusion is
   verified before opening.
5. **Record the margin as a preregistered constant** (D-02 approved +0.10; Fixture B uses 0.15 only
   to demonstrate a flip at a larger margin).

Until (1)–(5) are recorded, this remains a recommendation. Nothing is frozen, and no G5 statistic has
been computed.
