# G5 Per-Category Allocation and Confirmatory Population Selection Procedure

**Status:** DRAFT (Decision 4 prerequisite 3). Not yet executed. No holdout opened.

## Population

- Confirmatory population: 316 holdout sequences (sealed; H-4 custody).
- Per-category balance: 10 categories (apple, banana, bottle, bowl, cake, cup, donut, orange,
  sandwich, vase) → target ~31–32 sequences per category where available.
- Sequences are selected from the sealed holdout pool by the custodian (Youssef Mekky) using
  the frozen frame manifest; selection is deterministic given the manifest and a published seed.

## Allocation procedure

1. Start from the sealed holdout pool (G5_HOLDOUT_RESERVATION.json) with content-hash
   verification of the frame manifest.
2. Stratify by category; within each category sort by canonical sequence id.
3. Draw `floor(316 / 10) = 31` sequences per category (310) plus 6 extra allocated to the
   categories with the largest remaining pool, in category-id order, to reach 316.
4. Record the selected sequence ids, their category, and the selection seed in the frame
   manifest; compute and publish the frame-manifest sha256.
5. No sequence may be added or removed after the frame manifest is frozen; any change
   requires a new freeze and new hashes.

## Confirmatory population selection discipline

- Selection happens **after** H-7 freeze and **before** H-8 opening.
- Selection is performed by the custodian, not the agent; the agent only verifies hashes.
- The selected population is published (sequence ids + category) so independent recomputation
  is possible.
PY