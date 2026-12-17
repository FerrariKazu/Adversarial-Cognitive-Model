# RHAN-ATLAS — R4f-B Task A: physical-object identity qualification

Generated: 2026-12-02T16:43:44.206581+00:00

Manifest-level and content-audit-level only. No sealed replication images,
masks, teacher features, or annotations were opened.

## 1. CO3D identity semantics

- CO3D v2 exposes **no** physical-instance identifier (CO3D_IDENTITY_SCHEMA_AUDIT.md).
- `sequence_name` = `<subset_id>_<sequence_number>_<n_frames>`.
- First token (`subset_id`) groups multiple captures of the same object instance.
- Same first token => STRONGLY_SUSPECTED same physical object.
- Different first tokens => UNKNOWN identity (not proven distinct).
- Absence of a detected duplicate does not prove distinctness.

## 2. Relationship classes

1. VERIFIED_SAME_OBJECT — geometry-confirmed duplicate pairs (pHash+ORB).
2. STRONGLY_SUSPECTED_SAME_OBJECT — shared CO3D subset (first token).
3. NO_DETECTED_RELATIONSHIP — content audit reviewed, no confirmation.
4. UNKNOWN — different first tokens; metadata cannot establish distinctness.

## 3. Per-category inventory

| category | seqs | frames | first-tokens | verified | suspected seqs | unknown | review |
|---|---:|---:|---:|---:|---:|---:|---:|
| apple | 20 | 160 | 14 | 0 | 10 | 10 | 3 |
| banana | 20 | 160 | 11 | 0 | 15 | 5 | 0 |
| bottle | 20 | 160 | 12 | 0 | 12 | 8 | 0 |
| bowl | 20 | 160 | 2 | 9 | 20 | 0 | 12 |
| cake | 20 | 160 | 16 | 0 | 7 | 13 | 0 |
| cup | 20 | 160 | 13 | 0 | 12 | 8 | 0 |
| donut | 20 | 160 | 16 | 0 | 7 | 13 | 2 |
| orange | 20 | 160 | 18 | 0 | 4 | 16 | 0 |
| sandwich | 20 | 160 | 15 | 0 | 9 | 11 | 0 |
| vase | 20 | 160 | 17 | 0 | 5 | 15 | 0 |

## 4. Cross-partition compromise

- apple: shared first tokens across partitions: {'train_vs_model_selection': ['350'], 'train_vs_replication': ['589', '606']}
- banana: shared first tokens across partitions: {'train_vs_model_selection': ['436', '589', '612'], 'train_vs_replication': ['434', '436', '577', '612'], 'model_selection_vs_replication': ['436', '612']}
- bottle: shared first tokens across partitions: {'train_vs_model_selection': ['579', '614'], 'train_vs_replication': ['46', '581']}
- bowl: shared first tokens across partitions: {'train_vs_model_selection': ['69', '70'], 'train_vs_replication': ['69', '70'], 'model_selection_vs_replication': ['69', '70']}
- cake: shared first tokens across partitions: {'train_vs_model_selection': ['407', '420'], 'train_vs_replication': ['407', '620'], 'model_selection_vs_replication': ['407']}
- cup: shared first tokens across partitions: {'train_vs_model_selection': ['604', '612'], 'train_vs_replication': ['610', '620']}
- donut: shared first tokens across partitions: {'train_vs_model_selection': ['374'], 'train_vs_replication': ['369']}
- orange: shared first tokens across partitions: {'train_vs_model_selection': ['387'], 'train_vs_replication': ['391']}
- sandwich: shared first tokens across partitions: {'train_vs_model_selection': ['369', '378'], 'train_vs_replication': ['369', '426'], 'model_selection_vs_replication': ['369', '373']}
- vase: shared first tokens across partitions: {'train_vs_model_selection': ['398'], 'train_vs_replication': ['398'], 'model_selection_vs_replication': ['398']}

## 5. Verdict

- Replication partition remains compromised at subset-group level.
- bowl is the binding constraint (3 real subset groups: 69, 70, 602).
- All distinct-first-token counts are upper bounds, not proof of distinct physical objects.
- Use 'subset_group_disjoint' terminology where independence is not established.

## 6. Boundaries honoured

- Sealed replication images/annotations not opened.
- G5 holdout plaintext not accessed.
- No Git commits.

