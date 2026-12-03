# H-2a Threshold Validation — Development Controls Only

**Status:** VALIDATED · **THRESHOLDS UNCHANGED** · **PENDING OWNER FREEZE RECORD (H-2a)** ·
**NO HOLDout VERDICT USED** · **NOTHING FROZEN**
**Date:** 2026-11-29
**Artifact:** `G5_H2A_THRESHOLD_VALIDATION.json`
**Reproduce:** `PYTHONPATH=. python scripts/g5_h2a_threshold_validation.py`

---

## 1. What was validated

The provisional table in `G5_NEAR_DUPLICATE_AUDIT_SPEC.md` §7 was tested against the prescribed
development controls: synthetic positive controls (re-encode, resize, crop), the recorded known
same-object pair, 100 cross-category negative pairs, 100 same-category/different-sequence negative
pairs, and DINOv2 CLS negative cosines. Only the 116 acquired development frames were read. No
holdout image, mask, label or verdict was touched.

| Threshold | Provisional value | Result |
|---|---|---|
| pHash confirm | ≤ 4 | **passes** with multi-crop pHash |
| pHash review | 5–8 | **unchanged**; not reached by any control |
| DINOv2 confirm cosine | ≥ 0.95 | passes (negative controls max well below) |
| DINOv2 review cosine | 0.90–0.95 | unchanged |
| Stage-C inlier ratio / count | ≥ 0.30 / ≥ 30 | unchanged; no change requested |

## 2. Positive controls

| Transform | Cases | Single pHash max | Multi-crop pHash max | Misses at confirm (multi) |
|---|---:|---:|---:|---:|
| JPEG re-encode, q = 75 | 20 | 0 | **0** | 0 |
| Resize to 50 % and back | 20 | 2 | **0** | 0 |
| Crop 5 % per side, resized back | 20 | **18** | **2** | **0** |

**Finding.** A single pHash is robust to re-encode and resize but **not to a 5 % crop**: distances of
8–18 put the pair at review or clear, so a single-hash procedure would silently miss crop-level
near-duplicates. The specification's parenthetical that confirm ≤ 4 covers "re-encode, crop, resize"
is therefore wrong for crop.

**Fix, without changing any threshold.** Compute pHash on three centre crops (0 %, 5 %, 10 % per
side) and take the **minimum** Hamming distance over the 3 × 3 variant pairs. Every positive control
then falls at ≤ 2, i.e. confirm level. This is a procedure addition, not a threshold change. The
9 × 7-band blocking rule still guarantees recall for a distance ≤ 8: if the minimum variant distance
is ≤ 8, that variant pair shares a band and survives blocking.

**Recorded known same-object pair.** `12_108_643` ↔ `12_104_640`: dHash 0/1 and **pHash 0/2**,
recorded in the contamination report; max 2 ≤ 4, confirm level. The images are not local and this
value was **not recomputed**. The orange pair's pHash was never recorded (only dHash 0–7), so it
cannot be cited as a pHash positive control; the multi-crop synthetic controls stand in for the
crop case.

## 3. Negative controls

| Population | Pairs | pHash min | pHash median | Confirm ≤ 4 | Review 5–8 |
|---|---:|---:|---:|---:|---:|
| Cross-category | 100 | 18 | 28 | **0** | 0 |
| Same-category, different sequence | 100 | 12 | 28 | **0** | 0 |

DINOv2 CLS cosine: 0 confirm-level pairs (≥ 0.95) and 0 review-level pairs (0.90–0.95) in both
populations. The nearest same-category, different-sequence pair stays below 0.90, so the embedding
threshold is not saturated by category appearance alone.

## 4. Recommendation to the owner

**Freeze the §7 values unchanged**, and freeze the procedure as: multi-crop pHash (0/5/10 %), minimum
Hamming over variants, then the existing 9 × 7 blocking, DINOv2 cosine, and stage C. The proposed
H-2a record text:

> The near-duplicate thresholds in §7 are frozen as provisional values: pHash confirm ≤ 4, review
> 5–8; DINOv2 cosine confirm ≥ 0.95, review 0.90–0.95; stage-C inlier ratio ≥ 0.30 and count ≥ 30.
> pHash is computed on centre crops at 0 %, 5 % and 10 % per side and the minimum Hamming distance
> over variant pairs is used. Validation: `G5_H2A_THRESHOLD_VALIDATION.json`, 60 synthetic positive
> controls (max distance 2), 200 negative pairs (0 confirm, 0 review), development images only.

**This document does not freeze anything.** H-2a is an owner-signed record citing this artifact; the
audit artifact must then record that record's hash.

## 5. Limitations

- The orange same-object pair has no recorded pHash and its images are not local.
- DINOv2 positive controls were not run (negative-control cosine only); stage C was not exercised.
- Synthetic transforms use Pillow; real CO3D re-encodes may differ in chroma subsampling.
- Development images only, 20 positive samples; no holdout verdict informed any value.
- Multi-crop pHash changes the audit procedure and must be signed, not assumed.
