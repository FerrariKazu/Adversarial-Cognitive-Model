# H-0 Freeze Candidate — For Owner Signature

**Status:** `H0_OWNER_SIGNED_SELECTION_COMMITTED` · **frozen = true (selection commitment only; n/H-7 open)** ·
**NO RESERVATION · NO SEALING · NO AUDIT · NO OPENING**
**Date:** 2026-11-29
**Machine artifact:** `14_VALIDATION/G5_H0_FREEZE_CANDIDATE.json`
**Content root:** `fab2fa6bd5c1489f1bb948b8d192c4d02ea2e5171ae743fe9d5dcf85da1c7aad`
**Ranking digest:** `86154c441a88d8e5084a08989857daad7de3cfa99b753b7bbf84dd8f68191c8a`
**Reproduce:** `PYTHONPATH=. python scripts/build_g5_h0_freeze_candidate.py`
**Verify:** `PYTHONPATH=. python scripts/build_g5_h0_freeze_candidate.py --check`

This is the exact artifact the owner signs to freeze H-0. It contains no approval and no
signature. `verify_h0_freeze_candidate` refuses any payload that claims `frozen: true`.

---

## 1. What is being frozen (and what is not)

| Frozen by this artifact | Not frozen by this artifact |
|---|---|
| Primary frame floor: **≥ 3 protocol-listed frames** (OD-D14-1) | n per category (H-7) |
| Sensitivity floor: **≥ 6 protocol-listed frames** (OD-D14-2) | The final confirmatory statistical preregistration (H-7) |
| Ten-category set (OD-D14-4) | ADR-016 and `g5-eval-v2` text |
| Many-view reserve excluded (OD-D14-3) | Near-duplicate thresholds (H-2a) |
| The deterministic selection rule, salt, seed and **full category-stratified ranking** | The evaluator hash |
| The evaluation-set rule: first *n* of each committed ranking | Model checkpoints and calibration |

The whole surviving pool is what a later seal covers. The ranking only determines which sealed
sequences are **evaluated** once n is frozen; it cannot add, remove or reorder a sealed sequence.

## 2. Population

| Item | Value |
|---|---:|
| Primary pool (≥ 3 frames) | **316** sequences |
| Sensitivity pool (≥ 6 frames) | **194** sequences |
| Categories | 10 (apple, banana, bottle, bowl, cake, cup, donut, orange, sandwich, vase) |
| Many-view reserve excluded | **10** sequences (`manyview_test_0`, one per category) |
| Binding category | **bowl, n = 10** |

Per-category primary counts: apple 30, banana 40, bottle 30, **bowl 10**, cake 38, cup 40,
donut 18, orange 40, sandwich 30, vase 40. Sensitivity counts: apple 15, banana 24, bottle 21,
**bowl 9**, cake 24, cup 22, donut 10, orange 23, sandwich 22, vase 24.

**Planning warning recorded with the candidate, not a change to it:** the 2026-11-29 closure study
shows the S-09 percentile LCB reaches nominal coverage only near n ≈ 10 per category, and that
type-I at the boundary is ~0.10 at n = 3. Bowl's 10 is exactly at the threshold; any audit exclusion
in bowl pushes it below nominal and should trigger the OD-D14-6 stop-condition analysis rather than
a quiet reallocation.

## 3. Selection rule and commitments

- **Rule:** `sha256_random_rank_per_category`.
- **Encoding:** `SHA-256(salt | seed | category | sequence_id)`, sort ascending, tie-break by
  `sequence_id` (defensive only).
- **Salt:** `h0-category-stratified-random-rank-v1`.
- **Seed:** `20261129`.
- **Commitment status:** both were fixed before any training, pilot or holdout outcome, and are not
  derived from performance. Changing either is a protocol deviation.
- **Full ranking committed:** every category's entire surviving pool is ranked and hashed. Any
  future per-category n simply takes the first n. H-7 chooses n; it cannot choose sequences.

## 4. Model independence (verified, not asserted)

Inputs consulted: the upstream CO3D v2 few-view test set lists, inventory metadata (category,
sequence ID, split, frame counts), the sequence exposure classification, the quarantine registry,
the pre-committed seed/salt, and the approved OD-D14-1…6.

Inputs excluded: images, masks, annotations, labels, candidate or comparator model outputs,
development pilot results, confirmatory holdout outcomes.

The ranking function takes only `(salt, seed, category, sequence_id)`. `verify_h0_freeze_candidate`
re-derives every category's ranking and refuses a mismatch. Tests assert order-independence and
that the selection is a prefix of the committed ranking.

## 5. Provenance

| Input | Recorded |
|---|---|
| Candidate-pool artifact | `G5_HOLDOUT_POOL_DRAFT.json`, root `3c0fa98b0d53e4d09b766d191802c7dee9fba2a8d822737ba74df12638910afc` |
| Inventory | `research/stage1d_m1_approval_capacity_v1/co3d_exact_sequence_inventory.csv` (hash in the pool artifact) |
| Exposure classification | `G5_SEQUENCE_EXPOSURE_CLASSIFICATION.json`, 1,019 sequences, 0 eligible |
| Quarantine registry | `G5_QUARANTINE_REGISTRY.json`, 2 sequences excluded |
| Upstream split | `set_lists_fewview_test.json`, release `co3dv2_231130`, per-member hashes recorded |
| Many-view reserve | the ten `manyview_test_0` IDs, recorded in the pool artifact and in this candidate |

## 6. Signature block (signed)

| Field | Value |
|---|---|
| Approver | FerrariKazu |
| Role | Owner |
| UTC date | 2026-11-29T01:55:00Z |
| Decision | ☑ Freeze H-0 as specified  ☐ Reject  ☐ Amend (record the amendment) |
| Signature / reference | `OWNER-SIGN-OFF-H0-2026-11-29` (root `fab2fa6bd5c1489f1bb948b8d192c4d02ea2e5171ae743fe9d5dcf85da1c7aad`, ranking `86154c441a88d8e5084a08989857daad7de3cfa99b753b7bbf84dd8f68191c8a`, seed `20261129`) |

**Signed 2026-11-29T01:55:00Z.** This freezes the H-0 selection commitment (`OD-D14-1` … `OD-D14-6`, salt, seed, and full category-stratified ranking) — **not** the final sample size *n* or statistical preregistration (H-7). H-1 reservation/sealing still requires a **named custodian**.

## 7. What this document did not do

No sequence reserved, audited, sealed or opened; no image, mask or label read; no model trained or
calibrated; no threshold, margin, estimand or category set changed; no ADR-016 or `g5-eval-v2` edit;
no commit. G5 remains **NOT RUN**; G4 remains **FAIL**.
