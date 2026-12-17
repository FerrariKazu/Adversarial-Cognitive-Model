# RHAN-ATLAS R4g — Frozen Research Protocol

Status: **FROZEN before training.** This document fixes the hypothesis, populations,
inputs, variants, endpoints, statistics, gates and decision rules. Any later
deviation is recorded as a deviation with its evidence, not silently applied.

## 1. Question

Can RHAN learn a *better object-level visual representation* by integrating
complementary observations of a single object, while preserving instance
identity, distinguishing detail and evidence provenance — better than frozen
DINOv2 features, mask pooling, and the existing no-canvas R4 baseline?

This is deliberately narrower than "a larger memory". Evidence retention and
reconstruction (R4f-C1) are established facts, not re-tested here.

## 2. Populations (sequence-level, never frame-level splits)

| partition | sequences | frames | role |
|---|---|---|---|
| `train` | 100 (R4e-B train) | 800 | training |
| `dev_select` | 50 (R4e-B MS) | 400 | checkpoint selection |
| `dev_ms` | 46 (R4f-B MS) | 368 | already exposed; model-selection evaluation only |
| `independent` | 45 (R4g, unused CO3D groups) | 360 | frozen final evaluation; opened once |

`independent` was selected from CO3D groups (first sequence token) that appear in
**no** prior R4 manifest and in none of: G5 holdout reservation, exposure ledger,
stage-1c consumed mapping, committed acquisitions, or materialised trees. The
R4f-C1 replication partition is not read. Bowl has no remaining unused group; it
is absent from `independent` and this is reported, not hidden.

CO3D provides one foreground object per sequence. Same-instance retrieval is
therefore operationally **sequence-level identity retrieval**; physical-instance
identity is not independently annotated.

## 3. Inputs

Frozen DINOv2 ViT-B/14, checkpoint SHA-256
`0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`, layer 11,
518×518, 14 px patches → **37×37×768** (verified programmatically).

Four views per frame, image and mask sharing one crop/resize:

1. `global_full` — centred square (the R4b/R4e geometry)
2. `global_obj` — object bbox + 50% margin
3. `local_tight` — object bbox at 70%
4. `local_part` — 80% bbox offset toward a part (deterministic per frame)

Mask threshold: CO3D soft mask `> 127`. Patch visibility: object coverage of the
14×14 patch `>= 0.25`. A view is a valid positive only if it sees `>= 5%` of the
object pixels and `>= 8` visible patches. Invalid views are cached and flagged,
never used as alignment positives.

## 4. Variants (controlled)

| id | content |
|---|---|
| B0 | frozen DINOv2 + mask-weighted mean (no parameters) |
| B1 | existing R4 `B_no_canvas` model, matched R4 glimpse protocol |
| B2 | object aggregator + LeJEPA alignment + SIGReg |
| B3 | B2 + patch-level instance binding |
| B4 | B3 + training-only copy-paste |

B4 is only interpreted relative to B3. Copy-paste never appears at evaluation.

## 5. Primary endpoint (frozen)

Within-category, cross-frame, sequence-level same-instance retrieval.

- Frame representation = L2-normalised mean of `global_full` and `global_obj`
  view embeddings (multi-view). Single-view = `global_full` only.
- Gallery = frames of the same category, excluding **all** frames of the query's
  own frame. Positives are other frames of the query's sequence.
- Report Recall@1, Recall@5, mAP, query counts, per-category and per-sequence
  results, and the single-view condition.

## 6. Secondary endpoints

- Semantic probe: multinomial logistic regression trained on `train` embeddings,
  evaluated on `dev_ms` / `independent`; balanced accuracy, per category.
- Cross-view consistency: cosine(`global_full`, `global_obj`) and local pairs.
- Unique-evidence probe: query with `local_part`, gallery from global views of
  other frames; a representation that averages away part detail loses this.
- Reliability diagnostic: top-1 confidence, ECE (10 bins), Brier, error-detection
  AUROC, selective accuracy at 50% coverage.
- Collapse diagnostics: variance, effective rank, covariance spectrum, pairwise
  cosine. Reconstruction is reported only as prior R4f-C1 context (secondary).

## 7. Statistics

- 3 deterministic seeds: 20261210, 20261211, 20261212.
- Paired bootstrap over **sequences**, 10,000 resamples, 95% percentile CI.
- Point estimates and CIs for every variant; paired differences vs B0 and vs the
  strongest baseline on the same population.
- With 45 independent sequences, the attainable minimum detectable effect is
  reported; category-level results are shown, not hidden in an average.

## 8. Engineering gates (proposed R4 gates, not canonical thresholds)

- training <= 15 min per seed/run on the RTX 4060;
- inference overhead <= 1.5× the matched no-canvas B baseline;
- no unbounded memory growth (fixed 4 views/frame, cached features);
- peak GPU/RAM within 8 GB / 8.3 GB.

## 9. Decision rule

`PASS_CANDIDATE` requires **all** of:

1. Paired 95% CI of mAP difference vs B0 (independent) excludes 0 and is positive.
2. Same positive advantage over the strongest other baseline on the same data.
3. Multi-view > single-view with a CI excluding 0.
4. Semantic balanced accuracy does not collapse (>= B0 − 0.05 absolute).
5. Unique-evidence probe does not degrade vs B0.
6. No collapse (effective rank > 8; no zero-variance dimensions).
7. No leakage; provenance valid; engineering gates met.

Otherwise: `RESEARCH_RESULT_ONLY` (scientific signal but gate failure),
`NO_CANDIDATE` (no advantage), `BLOCKED_BY_DATA`, or `INVALID_EXPERIMENT`.

Phase 2 (FactorCL-inspired shared/private) and Phase 3 (CAFE-inspired fusion)
are only attempted if Phase 1 shows a retrieval advantage; otherwise they are
documented as not justified rather than added speculatively.

## 10. Claim labelling

Every result is labelled Specified / Implemented / Functionally verified /
Experimentally demonstrated / Generalized. Nothing in this protocol authorises a
change to canonical RHAN architecture, thresholds, or the 16 ambitions.
