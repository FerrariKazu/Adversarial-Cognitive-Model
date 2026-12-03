# G5 Near-Duplicate Audit — Procedure Specification (H-2)

**Status:** **H-2A THRESHOLDS FROZEN (OWNER SIGNED 2026-11-29) — AUDIT NOT PERFORMED · NOTHING ACQUIRED · NOTHING SEALED** ·
**R-04 `confirmatory_holdout` GRANTED (2026-11-29)** · **CUSTODY: INDEPENDENT CUSTODIAN UNASSIGNED (`G5_CUSTODY_IDENTITY.json`, `custodian: null`)** ·
**LABELS NOT OPENED** · **G5 NOT RUN** · **G4 FAIL (unchanged)** · **U-01 OPEN** · **Wave 4 BLOCKED**
**Date:** 2026-11-28
**Governs:** H-2, the image-level duplicate audit that must run between reservation (H-1) and
sealing (H-3). Pool and counts: `G5_HOLDOUT_RESERVATION_DRAFT.md`.
**Decision it feeds:** whether any candidate sequence may remain in the confirmatory pool.

A sequence ID proves nothing about object independence. The two known same-object pairs —
apple `12_108_643` / `12_104_640`, orange `120_14053_27893` / `120_14058_28338` — are distinct
CO3D sequences of the same physical object. The audit exists to find that relationship
between every candidate and every historically exposed sequence, at the image level.

The audit **may remove candidates and may never add one**. It never reads a class label or a
mask; every comparison is on pixels and image-level features.

---

## 1. Inputs and exact counts

| Side | Sequences | Annotated frames | Source |
|---|---:|---:|---|
| Candidate pool (floor ≥ 3) | 316 | 2,040 | authoritative few-view test partition minus the 120 exposed |
| Candidate pool (floor ≥ 6) | 194 | 1,555 | same, `six_frame` tier |
| Reference: historically exposed | 1,019 | 174,098 | exposure classification; 763 train, 136 dev, 120 test |

The audit runs on the pool that H-1 reserved — not on a sample of it. All 1,019 exposed
sequences are reference, across all splits: exposure is about what touched development, not
about which split the sequence sits in.

Naive pairwise comparison is 2,040 × 174,098 ≈ 3.6 × 10⁸ frame pairs and is not attempted.
The three stages below reduce it: prefix-blocked hashing, one embedding matrix product, then
geometric verification only inside the review band.

## 2. What must be acquired before the audit can start

| Item | Requirement |
|---|---|
| Candidate frames | every annotated frame of every reserved sequence, at the resolution CO3D ships |
| Reference frames | every annotated frame of all 1,019 exposed sequences (174,098) |
| Image integrity | SHA-256 of each file recorded; decode checked; frame number parsed from the CO3D path and matched to the annotation record |
| Embedding model | DINOv2 ViT-B/14 weights, SHA-256 recorded. **Not present locally** (`checkpoints/` holds only `Zone.Identifier` stubs); obtained under its own licence and used only for the audit |
| Compute | CPU for hashing; one GPU for embeddings; no network during the audit run |

**Fail-closed rules.** A missing, unreadable or mis-decoded candidate frame aborts the audit
— non-duplication cannot be asserted over an incomplete candidate. A missing reference frame
aborts as well, because a candidate's exclusion cannot be ruled out. There is no "skip and
continue" mode, and no partial verdict is ever promoted to `clean`.

## 3. Stage A — perceptual hash (all pairs, blocked)

1. Decode, convert to 8-bit grayscale, resize to 32 × 32 with an area filter.
2. 2-D DCT-II; take the top-left 8 × 8 block **excluding the DC term** (illumination
   invariance) and threshold each of the remaining 63 coefficients at the block median →
   **63-bit pHash**. The earlier "64-bit" label in this specification was an error: the DC
   coefficient is excluded, so the hash has 63 bits, not 64. (`rhan_atlas/audit/near_duplicate.py`
   encodes 63 bits; the test `test_phash_is_63_bits_not_64` pins this.)
3. Store the hash with `(sequence_id, frame_number)` and the image's SHA-256. Hashes are
   computed once and are part of the audit record.
4. **Blocking:** split each 63-bit hash into **nine 7-bit bands** (9 × 7 = 63). Two frames
   are compared only when they share at least one band exactly.

   **Recall guarantee (mathematical).** The review ceiling is Hamming distance 8 (confirm
   ≤ 4, review 5–8). For any two 63-bit strings at Hamming distance d ≤ 8, distributing d
   bit-flips across 9 bands, the pigeonhole principle forces at least one band to have zero
   flips, hence to match exactly; that pair therefore shares a band and survives blocking.
   So every pair with d ≤ 8 reaches the exact Hamming comparison. A pair may also survive
   with d ≫ 8 (up to 63); blocking is a recall device, never a decision, and the exact
   distance is computed on survivors. The previous 4 × 16-bit design only guaranteed recall
   for d ≤ 3 and could silently drop pairs in the 4–8 review band; that is corrected here.

   Adversarial tests: `tests/test_rhan_atlas_g5_near_duplicate_blocking.py`
   (`test_blocking_recalls_every_pair_within_review_ceiling`,
   `test_blocking_does_not_guarantee_distance_9`,
   `test_bit_flips_distributed_across_every_band_still_recalled_at_8`).
5. Hamming distance is computed on survivors.

Bands are a recall device, not a decision: no verdict is issued from band equality alone.

## 4. Stage B — DINOv2 embedding similarity

1. DINOv2 ViT-B/14, frozen, no fine-tuning, input 518 × 518 (aspect-preserving resize plus
   centre crop), CLS token, L2-normalised → 768-d unit vector per frame.
2. Similarity is cosine similarity, computed as one matrix product
   `C (n_candidate × 768) · Rᵀ (768 × 174,098)`; 174,098 × 768 float32 is ≈ 535 MB, so the
   reference matrix fits in memory and is cached to disk with its own hash.
3. Recall that these are whole-frame embeddings: two captures of the same object from
   different viewpoints are not guaranteed to be close, which is why stage C exists and why
   the embedding bands are deliberately wide (§7).

## 5. Stage C — local-feature verification (review band only)

Applied to pairs that stage A or B places in the review band, never to the whole corpus:

1. ORB (or SIFT where licensing permits) descriptors on grayscale, 2,000 keypoints per frame.
2. Ratio-test matches (Lowe 0.75), then RANSAC homography at 3 px reprojection.
3. Record inlier count and inlier ratio. A pair is **confirmed near-duplicate** when the
   inlier ratio ≥ 0.30 with ≥ 30 inliers, or when pHash Hamming ≤ 4 regardless of geometry
   (the latter catches re-encodes and crops).

This stage is mask-free: it never uses the CO3D object mask, so the audit never opens a
holdout annotation.

## 6. Sequence-level decision rule

The evaluation unit is the sequence, so the verdict is per sequence and conservative:

1. A candidate frame's pHash role is **confirm** if Hamming ≤ 4, **review** if 5–8,
   and **clear** if ≥ 9. A pHash distance in the review band does **not** flag the frame on
   its own; it routes the pair to stage C, where geometry decides (inlier ratio ≥ 0.30 and
   ≥ 30 inliers confirms). A pHash distance ≤ 4 flags the frame regardless of geometry
   (re-encodes and crops). This replaces the earlier "pHash Hamming ≤ 8 flags" wording, which
   contradicted the review band and made stage C unreachable for pHash.
2. Cosine role: **confirm** if ≥ 0.95, **review** if 0.90–0.95, **clear** if < 0.90; the same
   rule applies (review routes to stage C; confirm flags unconditionally).
3. A candidate **sequence is excluded** if any of its frames is flagged against any reference
   frame. Sequences are never partially kept: excluding single frames would leave the rest of
   the capture in the pool and invite the same object back through another frame.
3. **Transitive closure.** If candidate A is excluded for matching reference B, and candidate
   C matches a frame of A, C is excluded too. The closure is computed over the match graph
   until it is stable, so a duplicate chain cannot retain a member.
4. No sequence is ever added, substituted, or re-ranked. The surviving set preserves the H-0
   canonical order; removals are recorded with their reason and the reference that triggered
   them.

## 7. Thresholds — FROZEN (H-2a Owner Sign-Off)

| Parameter | Frozen Value | Role |
|---|---:|---|
| pHash Hamming, confirm | ≤ 4 (multi-crop min over 0/5/10% center crops) | near-identical (re-encode, crop, resize) |
| pHash Hamming, review | 5–8 (multi-crop min over 0/5/10% center crops) | enter stage C |
| DINOv2 cosine, confirm | ≥ 0.95 | near-duplicate frame |
| DINOv2 cosine, review | 0.90–0.95 | enter stage C |
| Stage-C inlier ratio / count | ≥ 0.30 / ≥ 30 | geometric confirmation |
| Bands | 9 × 7 bit (63-bit hash) | blocking only (recall guarantee for d ≤ 8) |

These values were validated on development controls in `G5_H2A_THRESHOLD_VALIDATION.json`
(`positive_controls_pass: true` under multi-crop pHash, `negative_controls_pass: true`,
recommendation `FREEZE_THRESHOLDS_UNCHANGED_WITH_MULTICROP_PHASH_PROCEDURE`) and are
**frozen** by owner sign-off below. Freezing prevents post-hoc threshold tuning on holdout
verdicts.

### H-2a Owner Freeze Sign-Off

| Field | Value |
|---|---|
| **Frozen by** | FerrariKazu (Project Owner) |
| **Timestamp (UTC)** | `2026-11-29T04:13:00Z` |
| **Signature Token** | `OWNER-SIGN-OFF-H2A-2026-11-29` |
| **Calibration Evidence** | `RHAN-ATLAS/14_VALIDATION/G5_H2A_THRESHOLD_VALIDATION.json` |
| **Decision** | Freeze Stage A/B/C thresholds unchanged with multi-crop pHash (0/5/10% center crops) |

**Calibration / validation of the rule itself** (runs on development images, never on the
holdout first):

- **Positive control:** the two known same-object pairs must both be flagged at the confirm
  level. If either is missed, the thresholds are too tight and are widened before any
  holdout verdict exists.
- **Negative control:** 100 cross-category frame pairs and 100 same-category pairs from
  different, non-sibling sequences must not be flagged at the confirm level.
- The calibration set, its verdicts, and the resulting threshold record are part of the audit
  lineage. Calibration may not use any holdout verdict.

## 8. Output — content-addressed audit record

One artifact, `G5_NEAR_DUPLICATE_AUDIT.json`, written by the custodian and immutable once
issued:

| Field | Content |
|---|---|
| `schema`, `audit_id`, `generated_at_utc` | identity of the run |
| `inputs` | SHA-256 of the candidate manifest, the exposure classification, the image inventory, the DINOv2 weights, and this specification |
| `procedure` | threshold record hash; code commit; library versions; pHash, embedding and stage-C parameters actually used |
| `coverage` | candidate and reference frame counts, decode failures (must be 0), reference matrix hash |
| `matches` | every flagged pair: candidate `(sequence_id, frame)`, reference `(sequence_id, frame)`, pHash distance, cosine, inlier count/ratio, deciding stage |
| `exclusions` | sequence-level verdicts with the triggering match and closure depth |
| `verdicts` | one record per candidate sequence: `excluded` / `clean`, never `eligible` |
| `attestation` | custodian identity, that no label or mask was read, and the parent audit hash if this supersedes an earlier run |
| `root_sha256` | canonical-JSON content root over everything above except `generated_at_utc` |

Rules for the record: append-only (a re-run is a new artifact citing the previous root, never
an edit); verdicts are `excluded` or `clean` only — a `clean` verdict is a statement that this
procedure found no match, not that the sequence is confirmatory-eligible, and the pool keeps
`confirmatory_eligible: false` until H-3; every image's SHA-256 is recorded so the pixel set
behind a verdict can be re-checked without re-running the audit.

Expected scale: 176,138 images total, ≈ 17 GB at CO3D's JPEG sizes; pHash on CPU in under an
hour, embeddings roughly an hour on one GPU, stage C only on the review band. The audit is
therefore cheap enough that there is no reason to shrink the reference set.

## 9. What this audit does not do

- It does not open, read or infer any class label, and it never uses object masks.
- It does not add, substitute or re-rank a candidate.
- It does not reserve (H-1) or seal (H-3); it produces one input to the sealing decision.
- It does not certify object disjointness — a no-match verdict is evidence of independence at
  the image level, not proof that the physical object never appeared in development.
- It does not authorise data acquisition; that is the named custodian's act under the custody
  chain (R-04's institutional-authorization aspect is covered by the professor permission — see
  `G5_D14_DESIGN_AMENDMENT.md` §D.1).

If the surviving count in any category falls below ten, the audit's output triggers D-14's
reopen clause. That is a pre-registered consequence of this procedure, not a reason to relax
it.

## 10. Interaction with the proposed D-14 amendment

`G5_D14_DESIGN_AMENDMENT.md` (**DRAFT, NOT OWNER-APPROVED**) proposes six owner decisions. Two
of them change what this specification's output feeds, and one adds an obligation to it:

| Proposed decision | Effect on this audit's output |
|---|---|
| OD-D14-1 primary floor ≥ 3 frames | the candidate population is the 316-sequence pool, not a smaller floor's pool |
| OD-D14-2 sensitivity population ≥ 6 frames | the same audit supplies surviving counts for the 194-sequence sensitivity population; **one audit, two reported tiers** — no second audit and no second threshold |
| OD-D14-5 unequal per-category counts | the per-category surviving counts are the `n_i` inputs to the power calculation; a category falling to a very small count raises SE rather than triggering a drop |
| OD-D14-6 stop condition | if the surviving `n_i` cannot reach the preregistered power, the study reports the achievable MDE or awaits a separately authorised source; it does **not** loosen a threshold here to keep a category alive |

**Unchanged by the amendment:** the thresholds, the three stages, the sequence-level exclusion
rule, the transitive closure, the content-addressed append-only artifact, and the
`clean`/`excluded` verdict vocabulary. Nothing in the amendment authorises the audit to run,
and no threshold is frozen by it.
