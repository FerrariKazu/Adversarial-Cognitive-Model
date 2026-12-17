# RHAN R4e — Sampling Design Reconciliation Report

## Original design (150 sequences)

- Train: 100 (10/category × 10 categories) — balanced.
- Model selection: 25 (2-3/category) — **not balanced, underpowered**.
- Independent replication: 25 (2-3/category) — **not balanced, underpowered**.

The 100/25/25 allocation does not provide 5 sequences per category in each evaluation partition, despite the stated intent. Per-category evaluation counts are 2-3, insufficient for per-category claims and underpowered for pooled LCB95 thresholds.

## CO3D availability (upper bound)

CD indexes contain ~6926 sequences across the 10 categories (apple 921, banana 677, bottle 852, bowl 707, cake 484, cup 605, donut 278, orange 923, sandwich 396, vase 1083). This is an upper bound; eligibility filtering (consumed/holdout/exposed/R3/R4) must be applied, and same-object/near-duplicate dedup is required.

## Option comparison

| | Option A (150) | Option B (200) |
|---|---|---|
| Train | 100 (10/cat) | 100 (10/cat) |
| Model selection | 25 (2-3/cat) | 50 (5/cat) |
| Replication | 25 (2-3/cat) | 50 (5/cat) |
| Per-cat eval | 2-3 | 5 |
| Adequacy | Inadequate | Adequate |

## Recommendation

Adopt **Option B (200 sequences)**: keep the 100 training sequences, expand each evaluation partition to 5/category. Do not modify the original manifest; preserve it and treat this as a reconciled proposal. Sequence IDs for the additional 25+25 require an eligibility/dedup audit; selection deferred to the acquisition gate (Task D). Independent replication partition remains untouched until the candidate is frozen.

Machine-readable: `RHAN_R4E_DATA_MANIFESTS_RECONCILED.json`.
