# RHAN-ATLAS — R4f-B Task B: population feasibility

Generated: 2026-12-02T16:44:31.518802+00:00

## 1. Populations

- Development: 150 sequences (R4e-B train+MS redesignated).
- Fresh model-selection: 46 sequences.
- Replacement replication (sealed): 45 sequences.

## 2. Group-disjointness

- MS vs development overlap groups: 0
- Replication vs development overlap groups: 0
- MS vs replication overlap groups: 0
- All disjoint: True

## 3. Per-category allocation

| category | available new groups | MS | replication | MS shortfall | rep shortfall |
|---|---:|---:|---:|---:|---:|
| apple | 81 | 5 | 5 | 0 | 0 |
| banana | 21 | 5 | 5 | 0 | 0 |
| bottle | 19 | 5 | 5 | 0 | 0 |
| bowl | 1 | 1 | 0 | 4 | 5 |
| cake | 65 | 5 | 5 | 0 | 0 |
| cup | 35 | 5 | 5 | 0 | 0 |
| donut | 43 | 5 | 5 | 0 | 0 |
| orange | 86 | 5 | 5 | 0 | 0 |
| sandwich | 57 | 5 | 5 | 0 | 0 |
| vase | 95 | 5 | 5 | 0 | 0 |

## 4. Bowl limitation

bowl has only 3 real subset groups in CO3D (tokens 69, 70, 602); two are
consumed by the development population, leaving one available new group. It
cannot support 5+5 group-disjoint fresh populations. Proposed documented
alternative: retain bowl in development only for the available group; limit
fresh MS to the single available group and replication to none; report bowl
independence claims as 'subset_group_disjoint not established'. Do not
silently drop bowl; record the limitation in the manifest.

## 5. Boundaries honoured

- Replication partition remains sealed (no images materialised).
- G5 holdout plaintext not accessed.
- No Git commits.

