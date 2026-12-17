# RHAN_R4H_READINESS_ASSESSMENT

## Hypothesis assessed

Preserve pretrained patch-level visual evidence and provenance, while building a separate object-centric state that accumulates complementary evidence across successive observations without discarding observation-specific information.

## Answer to the user's capability question

No. R4g did not demonstrate that RHAN can accumulate new visual evidence into an object-level belief state while keeping original evidence intact and improving as new observations arrive. R4g implemented frame/view aggregation, not recurrent belief revision.

## What R4g actually tested

- Same-frame crop fusion and cross-view aggregation.
- Cross-frame representation consistency within a sequence.
- Sequence-level retrieval identity.
- Semantic probe and local-detail retention.
- Collapse diagnostics.

## What R4g never implemented or evaluated

- Recurrent state update over time.
- Provenance-preserving evidence store.
- Redundant vs complementary vs contradictory evidence classification.
- Incremental improvement of an existing object state.
- Uncertainty-aware belief revision.
- Observation-specific retrieval after aggregation.

## Assessment of the R4h direction

### Logical support from R4b-R4g

Supported:
- Frozen DINOv2 patch features are strong and should be preserved.
- Mask-supervised aggregation can be implemented without harming patch features.
- Copy-paste is the only tested mechanism that creates genuinely new instance combinations and materially improves over collapsed B3.
- High cross-view consistency in collapsed variants is not object understanding; evidence must remain traceable.

Not supported:
- No experiment has shown that accumulating observations improves a state beyond selecting better frozen features.
- R4g's multi-view gain is small and mostly not statistically reliable.
- The endpoint is near ceiling, so integration gains are hard to detect.
- The proposed direction has not been tested against a strong "keep all evidence, retrieve at patch level" baseline.

### What should be retained

- Frozen backbone and checkpoint hash verification.
- Mask-aware view generation and validity gates.
- Sequence/group disjoint leakage controls.
- Sequence-level bootstrap and paired comparisons.
- Collapse diagnostics, but with corrected mean_pairwise_cosine.
- Copy-paste as a mechanism for creating nontrivial instance variation.

### What should be abandoned or not assumed

- Replacing frozen patch evidence with a single 256-dim vector.
- Alignment objectives that can be satisfied by low-rank solutions.
- Treating high cross-view cosine as evidence of understanding.
- Retrieval endpoints that are already near ceiling.
- B1-style reconstruction glimpse tokens as a retrieval baseline.

### What remains unproven

- Whether a separate state can improve over preserving and retrieving original patch evidence.
- Whether accumulation helps under viewpoint change.
- Whether uncertainty/provenance can be maintained.
- Whether the state can distinguish redundant, complementary, and contradictory evidence.
- Whether incremental gains survive strong baselines.

### A genuinely discriminating next experiment would need

- A baseline that preserves all patch evidence and performs retrieval directly on frozen features.
- An evidence-accumulating state that cannot access the original evidence at retrieval time, or must use the state alone.
- An endpoint that measures incremental improvement after each new observation, not only final retrieval.
- Queries designed to require complementary details from multiple observations.
- Contradictory/redundant observation conditions.
- Retention tests for unique local details.
- Provenance and uncertainty outputs.
- Avoidance of near-ceiling retrieval by using harder negatives, more categories, or cross-sequence distractors.

### Strongest arguments against the R4h direction

- It may add complexity without beating a simple "store all frozen evidence" baseline.
- Any learned state risks information loss; preservation of originals may make the state unnecessary.
- The observed multi-view gains are small and mostly not CI-significant.
- Copy-paste gains may reflect data augmentation rather than evidence accumulation.
- Without a harder endpoint, the experiment may again be inconclusive.

## Recommendation

Do not start implementation yet. First define a harder, provenance-aware endpoint and a strong all-evidence baseline. R4g supports preserving frozen patch evidence and improving instance variation, but it does not support recurrent accumulation. NO_CANDIDATE remains justified.
