# RHAN-ATLAS — R4f Task A: physical-object identity validation

Generated: 2026-12-02T16:10:19.397795+00:00

Manifest-level only. No sealed replication images, masks, features, or
annotations were opened.

## 1. CO3D identity semantics

- CO3D v2 exposes **no** physical-instance identifier in FrameAnnotation or
  SequenceAnnotation (CO3D_IDENTITY_SCHEMA_AUDIT.md).
- `sequence_name` = `<subset_id>_<sequence_number>_<n_frames>`.
- The first token (`subset_id`) groups multiple video captures of the **same**
  object instance (same subset).
- Therefore: same first token => strongly suspected same physical object;
  different first tokens => unknown identity (not proven distinct).

## 2. Classification tiers

1. Verified same physical object — geometry-confirmed duplicate pairs.
2. Strongly suspected same physical object — shared CO3D subset (first token).
3. No detected relationship — content audit reviewed, no confirmation.
4. Unknown identity — different first tokens; metadata cannot establish distinctness.

## 3. Per-category effective group counts

| category | seqs | distinct first-tokens (combined) | multi-seq tokens | content-audit UB |
|---|---:|---:|---:|---:|
| apple | 20 | 14 | 4 | None |
| banana | 20 | 11 | 6 | None |
| bottle | 20 | 12 | 4 | None |
| bowl | 20 | 2 | 2 | 9 |
| cake | 20 | 16 | 3 | None |
| cup | 20 | 13 | 5 | None |
| donut | 20 | 16 | 3 | None |
| orange | 20 | 18 | 2 | None |
| sandwich | 20 | 15 | 4 | None |
| vase | 20 | 17 | 2 | None |

## 4. Verdict

- bowl is the binding constraint: 2 first-token groups for 15 sequences.
- Content audit confirmed 10 duplicate pairs, all in bowl.
- Replication partition is compromised (first-token overlap in every category).
- Fresh acquisition with disjoint subset ids is required before replication.

## 5. Boundaries honoured

- Sealed replication images/annotations not opened.
- G5 holdout plaintext not accessed.
- No Git commits.

