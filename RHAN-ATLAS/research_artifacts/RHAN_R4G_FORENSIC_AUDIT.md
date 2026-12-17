# RHAN-ATLAS R4g Forensic Audit

Final experiment decision remains **NO_CANDIDATE**. This audit did not train models, tune checkpoints, acquire data, access sealed replication/G5, reopen the independent population, modify historical artifacts, or commit.

## 1. Verified data flow

Image/mask -> `scripts/r4g_data.py:build_views` -> 4 crops -> DINOv2 ViT-B/14 layer 11 -> `data/r4g_cache/*.npz` -> `scripts/r4g_experiment.py:embed_partition` -> `data/r4g_embeddings/*.npz` -> `evaluate_retrieval`.

Key constants: frame 518, patch 14, grid 37x37, feature dim 768, mask threshold 127, patch coverage 0.25, min visible patches 8, min object fraction 0.05. Checkpoint SHA256 `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`.

## 2. Audit A findings

- Partitions: train 100 seq/800 frames; dev_select 50/400; dev_ms 46/368; independent 45/360. 8 frames per sequence. Independent categories: apple, banana, bottle, cake, cup, donut, orange, sandwich, vase (bowl absent because no unused group).
- Sequence disjointness: all partition pairs share zero sequence IDs (`tests/test_r4g_object_centric.py:test_partitions_are_sequence_disjoint`).
- Group-token disjointness: train vs independent, dev_select vs independent, dev_ms vs independent all pass. Train vs dev_select share 17 first-token groups; dev_select was not used for R4g selection/training.
- Masks: 1920 files, 0 size mismatches, 32 empty masks. Soft foreground threshold 254, code threshold >127.
- Cached features: train 787, dev_select 389, dev_ms 360, independent 352; empty-mask frames skipped.
- Copypaste cache: 670 composites, 130 failures (`no non-overlapping donor placement`).

## 3. Audit B primary endpoint

- Representation: B0 frozen mask-weighted mean; B2/B3/B4 `ObjectAggregator` over 4 views; B1 mean glimpse tokens on dev_ms only.
- Gallery: within category, excludes query frame by frame_id; positives same sequence_id.
- Metrics: mAP query-weighted mean of per-query AP; R@1/R@5.
- Bootstrap: 10,000 resamples at sequence level. Reproduced B0 independent CI and paired B4-B0 CI.
- Important discrepancy: `same_frame` filtering uses frame_id string equality, so same-numbered frames in other sequences are also removed.
- Important discrepancy: "single-view" is query-side only; gallery remains multi-view.
- Query-weighted mAP means categories with unequal sequence counts influence the final value; dev_ms has bowl with 1 sequence.

## 4. Audit C collapse

Recomputed effective rank from saved independent embeddings:

| Variant | rank | mean var | top1 spectrum | top5 spectrum |
|---|---:|---:|---:|---:|
| B0 | 34.10 | 0.00097 | 0.139 | 0.465 |
| B2 | 5.04-5.69 | 0.00364-0.00373 | 0.344-0.369 | 0.901-0.952 |
| B3 | 4.79-5.46 | 0.00374-0.00380 | 0.350-0.370 | 0.926-0.956 |
| B4 | 19.06-21.63 | 0.00328-0.00363 | 0.151-0.173 | 0.518-0.572 |

Loss curves: B2/B3 alignment falls to ~0.0001-0.0004 while SIGReg remains ~0.001-0.002; instance loss remains ~0.008-0.012. B4 transfer loss dominates (~0.097-0.139 at epoch 6) and SIGReg stays ~0.017-0.018. SIGReg is present but not strong enough to prevent B2/B3 collapse; B4's additional transfer objective preserves rank.

Caveat: `mean_pairwise_cosine` is computed after centering and is approximately -1/(N-1), so it should not be cited as independent collapse evidence.

## 5. Audit D information preservation

Mean over seeds, independent population:

| Variant | primary mAP | semantic balanced acc | local-part query mAP | global consistency |
|---|---:|---:|---:|---:|
| B0 | 0.9510 | 0.9184 | 0.9141 | 0.9646 |
| B2 | 0.8081 | 0.9275 | 0.7211 | 0.9932 |
| B3 | 0.7931 | 0.9179 | 0.7117 | 0.9938 |
| B4 | 0.8754 | 0.8345 | 0.8271 | 0.9467 |

The learned heads preserve category-level information for B2/B3 but discard local distinguishing detail. High cross-view cosine is not proof of object understanding; for B2/B3 it accompanies collapse.

## 6. Temporal redundancy

Frame IDs are spaced roughly 29-30 indices over ~200-frame sequences (e.g. frame000001...frame000202). No timestamp field is present in the manifests. The frames are not adjacent duplicates, but they come from one capture of one object, so within-sequence retrieval is visually easy and frozen DINOv2 already reaches 0.951 mAP / 0.989 R@1.

## 7. Variant-specific gate outcomes

See `RHAN_R4G_VARIANT_GATE_RECONCILIATION.md`.

## 8. Source references

- `scripts/r4g_data.py`
- `scripts/r4g_models.py`
- `scripts/r4g_experiment.py`
- `scripts/r4g_report.py`
- `scripts/r4g_resources.py`
- `tests/test_r4g_object_centric.py`
- `RHAN_R4G_RESULTS.json`, `RHAN_R4G_RESOURCE_PROFILE.json`, `RHAN_R4G_LEAKAGE_AUDIT.json`, `RHAN_R4G_MASK_AUDIT.json`, `RHAN_R4G_DATA_MANIFESTS.json`, `RHAN_R4G_CHECKPOINT_INVENTORY.json`.

## 9. Unresolved

- Frame_id collision impact.
- Whether temporal viewpoint variation is sufficient.
- Full peak GPU/RAM measurement.
- Whether an evidence-preserving recurrent state can beat frozen features.
