# Comparator Development Benchmark — Prior-Only vs Patch-Energy vs a Visual Baseline

**Status:** NON-NORMATIVE DEVELOPMENT BENCHMARK · **ADR-016 PRIOR-ONLY REMAINS PRIMARY** ·
**NO COMPARATOR DECISION** · **NO HOLDout DATA** · **NO TRAINING**
**Date:** 2026-11-29
**Artifact:** `G5_COMPARATOR_DEV_BENCHMARK.json`
**Reproduce:** `PYTHONPATH=. python scripts/g5_comparator_dev_benchmark.py`

---

## 1. Protocol

| Item | Value |
|---|---|
| Population | 160 validation frames, 40 sequences, 10 categories |
| Excluded | none — every category now has a train-partition prototype |
| Prototypes | per-category mean unit DINOv2 tile inside train-partition GT boxes (76 frames) |
| Queries | 64 per frame for every method |
| Metric | evaluator AP50, per sequence, mean over sequences, percentile bootstrap over sequences (2,000 draws) |
| Boxes | fixed 8 × 8 tiles for the contract methods; 12 × 12 positions × 3 scales with greedy NMS to 64 for the flexible methods |

Four references were scored: the fixed-tile prior-only comparator, the fixed-tile patch-energy
comparator as proposed, and the same two scoring signals allowed to choose 64 **flexible** boxes.
The flexible variants test whether the signal localizes at all, separately from the contract's
fixed-tile box prior.

## 2. Results

| Method | Mean AP50 | 95 % CI | Mean best IoU | Top-1 hit @ IoU 0.5 |
|---|---:|---|---:|---:|
| prior-only, fixed tiles | **0.000** | [0.000, 0.000] | 0.135 | 0.000 |
| patch-energy, fixed tiles (proposed) | **0.000** | [0.000, 0.000] | 0.135 | 0.000 |
| patch-energy, 64 flexible boxes | 0.027 | [0.008, 0.056] | 0.443 | 0.019 |
| DINOv2 prototype, 64 flexible boxes | **0.164** | [0.098, 0.237] | 0.559 | 0.131 |

## 3. Findings

1. **The fixed 8 × 8 tile grid cannot reach IoU 0.5 by construction.** Its maximum possible IoU
   against these boxes is about 0.25, observed 0.135. Both fixed-tile references therefore have
   AP50 identically zero, for any scoring signal. This is a property of the box prior, not of the
   image evidence; observed best IoU is 0.133.
2. **Patch-energy as proposed is not a localization reference.** Fixed-tile AP50 is 0. Allowing
   flexible boxes raises it only to 0.027, and top-1 hit@0.5 is 1.9 %. The energy signal ranks
   textured regions, not the object.
3. **A credible visual baseline exists and is stronger.** The training-free DINOv2 prototype
   reaches AP50 0.164 and best IoU 0.559, about 6× the flexible patch-energy AP50 and 0.164 AP50
   above the fixed comparator. It is still weak — 13.1 % top-1 hit — which is expected from a
   prototype with no box regression and 76 training frames.
4. **The gap is large enough to matter.** The prototype-minus-patch flexible contrast is +0.137
   AP50 with non-overlapping intervals, and the proposed comparator's fixed-tile AP50 is 0.

## 4. Recommendation

**Do not adopt patch-energy as the comparator.** It is inadequate on this development population:
zero AP50 as specified and 0.026 at best with flexible boxes, against 0.109 for a simple
training-free visual baseline. This is a recommendation, not a substitution; ADR-016's prior-only
remains the primary comparator, and no comparator changes without an owner decision.

**Recommended stronger reference: a 64-query image-conditioned detector.** Specification for owner
consideration:

| Element | Proposal |
|---|---|
| Backbone | frozen DINOv2 ViT-B/14, the already-verified checkpoint (`0b8b82f8…8c73`); no backbone training |
| Head | 64 learned queries, cross-attention decoder, per-query objectness + 4-d box regression |
| Output | exactly 64 candidates per frame, scores in (0,1], no NMS beyond the 64 |
| Supervision | the same mask-derived boxes as RHAN; **development train partition only** |
| Calibration | validation partition only, after training; never on the confirmatory holdout |
| Compute | one consumer GPU, ≤ 2 GPU-hours; inference ≤ 20 ms/frame; < 100 M trainable parameters |
| Reproducibility | deterministic seed, frozen inference outputs, per-frame raw-output SHA-256, checkpoint SHA-256, config SHA-256, decoder version |
| Supervision parity | identical box set and split as the candidate; no extra labels, no teacher distillation from RHAN |
| Reporting | AP50 with the same evaluator and bootstrap; development frames only until H-4 |

**Blocker for training this reference:** the development train partition has 76 frames across ten
categories, which is still far too little to train a 64-query head. Track 4 has expanded the
supervision and features, but a detector needs substantially more frames before training is
defensible. Until then the detector remains a specification, not a trained comparator.

## 5. Limitations

- 160 validation frames, 40 sequences, 10 categories; no category excluded.
- CIs are wide; this is a screening benchmark, not a powered comparison.
- The prototype baseline uses no box regression, so its AP50 is a lower bound on what a trained
  64-query detector should reach. Per-category AP50 ranges from 0.005 (cake) to 0.471 (bottle), so
the mean hides large category variation.
- The flexible-box variant changes the box prior; it is used to diagnose the signal, not as a
  proposed comparator.
- Development data only; no holdout image, mask, label or outcome was consulted.

## Provenance

- `scripts/g5_comparator_dev_benchmark.py`; `G5_DEV_ANNOTATION_MANIFEST_ALL.json`,
  `G5_DEV_FEATURES_MANIFEST.json`, `G5_DEV_IMAGE_ACQUISITION.json`.
- `rhan_atlas/evaluation/prior_only.py`, `image_conditioned_prior.py`, `detection.py`.
- No commit. No training, calibration, seal or opening.
