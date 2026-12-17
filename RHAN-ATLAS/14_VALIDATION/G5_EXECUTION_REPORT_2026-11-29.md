# G5 Execution Report — 2026-11-29 (updated 2026-11-30)

**Owner:** FerrariKazu
**Custodian:** Youssef Mekky (`G5_CUSTODY_IDENTITY.json`, accepted 2026-11-29 09:05)
**Classification of entries:** `ACTUAL` (real data / real computation on this machine) vs
`FIXTURE-VERIFIED` (test code, not the real run) vs `NOT RUN` (blocked or not yet applicable).

Boundaries respected throughout: no model training, no calibration, no holdout annotation or mask
read, no threshold change, no gate-status promotion, no commit.

---

## 1. Custodian record — ACTUAL

`RHAN-ATLAS/14_VALIDATION/G5_CUSTODY_IDENTITY.json` records **Youssef Mekky** as the independent
custodian (not the owner), with signed acceptance at 2026-11-29 09:05. H-1/H-2/H-3/H-4 entry
points pass `require_independent_custodian` with this identity; the owner and placeholders are
still refused.

## 2. H-1 reservation receipt — ACTUAL (executed)

`RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_RESERVATION.json` (`reserved: true`, `sealed: false`,
`custodian: "Youssef Mekky"`, generated 2026-11-29T19:28:54Z) bound to the signed H-0 root
`fab2fa6b…7c7aad`, seed `20261129`.

* 316 candidate sequences, `reservation_sha256 65d35661…302266`.
* Selection committed before any audit verdict; the file was produced by the H-1 execute path, not
  by the draft.

## 3. Resolved reference inventory — ACTUAL

`RHAN-ATLAS/14_VALIDATION/G5_REFERENCE_FRAME_INVENTORY.json`
root `c871c3a726f6c05db6c69c977be62ca6eaee09e82e70356c1feef0a966c7603c`,
file sha256 `3a6ecc85a424cac5449cd29d725fd68b401a25fa192f5116b502a07448043c13` (3.3 MB).

* 1,019 sequences, 174,098 frames — **exact**: Σ `total_frame_annotations` over the 1,019
  exposed sequences = 174,098 (upstream metadata, sha256 `4b1b54dd…4c5a09`).
* Per-sequence counts agree with the CD central directories for all 5,064 indexed sequences
  (0 mismatches); the 2 sequences absent from those indexes (12 frames) come from local Stage 1B bytes
  whose SHA-256 is recorded.
* The manifest loads through `download_holdout.py` (1,019 sequences / 174,098 frames) and its content
  root recomputes.
* Per-category counts and the 8,545-vs-174,098 reconciliation are in
  `G5_REFERENCE_INVENTORY_RECONCILIATION.md`.

Side finding (ACTUAL): the exposure ledger's `union_frame_count: 8,545` does not reproduce from its
own evidence manifests; the true unique count is **8,000** (632 shared Stage 1B/1C keys, not 87).
All 8,000 are present in the 174,098 manifest. The correction is reported, not applied.

## 4. Image acquisition manifest and coverage — ACTUAL (complete)

All 26 missing central directories were fetched (range reads), then both sides were acquired by
`scripts/download_holdout.py` under the custodian identity.

| Side | Sequences | Frames | Failures | Elapsed | Manifest |
|---|---:|---:|---:|---:|---|
| Candidate | 316 / 316 | 2,040 / 2,040 | 0 | 500 s | `data/co3d/candidate_acquisition.json` |
| Reference | 1,019 / 1,019 | 174,098 / 174,098 | 0 | 3,794 s | `data/co3d/reference_acquisition.json` |

`complete: true` on both, every frame SHA-256 recorded, ~13 GB on disk. The combined
`data/co3d/frame_inventory.json` (candidate + reference) is what H-2 consumes.

Acquisition change (performance only, no semantic effect): `--bulk` fetches one contiguous byte
span per sequence and slices frames locally instead of one request per frame. The CDN throttles
per-connection and the aggregate throughput of 48 parallel requests was *lower* than one stream,
so bulk mode cut reference acquisition to ~63 min. Existing frames are skipped by size, so a
restart resumes. Per-frame path retained as fallback; both paths keep the CRC32/size checks.

## 5. H-2 audit report — ACTUAL (run completed 2026-11-30T08:48Z) · RESULT NOT SEALABLE

`RHAN-ATLAS/14_VALIDATION/G5_NEAR_DUPLICATE_AUDIT.json` (87.7 MB, `status: COMPLETED`,
schema `rhan-atlas/g5-near-duplicate-audit/v2`, root `acb8266f…5b6a5f`).
Custodian attested, no label or mask read, no threshold changed.

**Coverage — exact.** Candidate 2,040/2,040 (316/316 sequences), reference 174,098/174,098
(1,019/1,019 sequences), decode failures 0, `unresolved_pairs: 0`, all 18,512 review-band pairs
dispositioned (265 `confirmed_flag`, 18,247 `cleared_by_stage_c`).

**As-run verdict:** 316 excluded / 0 clean, i.e. the reserved pool would be emptied entirely.
Recorded counts: 60,799 pHash-confirm candidate×reference pairs, 1,513 cosine-confirm, 198
Stage-C confirms; 18,512 review-band pairs.

**Why that verdict cannot be sealed — degenerate all-black frames (ACTUAL, independently checked).**

The CO3D v2 231130 archives contain a small number of frames whose pixels are uniformly zero
(mean = 0, max = 0, single unique colour). They are genuine archive members: `fetch_member`
CRC32-verifies every extracted byte, and the same blank JPEG (identical SHA-256) appears under
*different categories and sequences*, which no real capture can produce.

| Side | All-black frames | Where |
|---|---:|---|
| Candidate | 344 / 2,040 | at least one in **all 316** sequences (1–3 each) |
| Reference | 176 / 174,098 | ~120 of 1,019 sequences (1–2 each) |

A constant image has zero AC coefficients, so its 63-bit pHash is all zeros regardless of size or
content; every blank frame therefore sits at Hamming distance 0 from every other blank frame, and
its DINOv2 CLS embedding is the same unit vector (cosine 1.0). Under the frozen rule — pHash ≤ 4
confirms unconditionally, "regardless of geometry" — blank matches blank and the sequence is
excluded. This is the unaddressed degenerate-input case of Stage A, not a threshold question.

Measured impact of the defect on the completed artifact (recomputed from its own `matches`, using
each image's pixels):

| Subset of the 316 candidate sequences | Sequences |
|---|---:|
| Excluded *solely* by blank↔blank confirmations | 290 |
| Excluded by a real-content match (pHash ≤4 on non-blank, cosine ≥0.95, or Stage C) | 26 |
| **Clean if blank frames were not evidence** | **290** |

The 26 real-content exclusions are spread over 8 categories (orange 7, banana 5, donut 4, bowl 3,
apple 2, cake 2, cup 2, sandwich 1); they are dominated by whole-sequence repeats (e.g.
`apple/606_94722_190029/frame000022` vs 20+ frames of `apple/569_82614_162976` at cosine
0.97–0.99) and are unaffected by the defect.

**Recommended amendment (needs owner + custodian signature; not applied here).** Declare a frame
non-evidential when it is single-valued (max = 0, or one unique colour) in Stage A and Stage B,
record such frames in the audit record with their counts, then re-run. Nothing else changes: the
same hashes, embeddings, thresholds, Stage C rule, closure and vocabulary. A re-run is a new
artifact citing root `acb8266f…5b6a5f` and takes under an hour on this machine.

## 6. Per-category surviving counts — NOT ISSUED

As-run: 0 in every category (consequence of §5). Defect-adjusted sensitivity, not a verdict:
290 sequences survive, 26 excluded. Per-category surviving counts are deliberately **not**
published as H-3 inputs until the amendment is signed and the audit is re-run, because the as-run
counts are invalid and the sensitivity numbers are not the frozen procedure's output.

## 7. H-3 seal — NOT RUN (blocked)

`G5_HOLDOUT_SEALED.json` does not exist. Sealing now would either empty the holdout (as-run
verdict) or use numbers the frozen procedure did not produce (sensitivity). `scripts/seal_holdout.py`
is implemented and refuses incomplete audits, mismatched categories, owner-as-custodian and subset
seals (`FIXTURE-VERIFIED`).

## 8. H-4 encrypted archive hash and custody receipt — NOT RUN (blocked)

H-4 depends on a sealed manifest. No archive exists. The receipt machinery was verified on a real
GPG AES-256 round trip (`FIXTURE-VERIFIED`): `gpg --list-packets` confirms AES-256, exact byte
recovery is re-hashed, tampering is refused, reference/excluded/mask/annotation files are refused,
and the receipt binds H-0/H-1/H-2/H-3/manifest/archive. `age` is not installed; GPG AES-256 is used.

## Performance changes made while running (no semantic change)

* `scripts/download_holdout.py`: `--bulk` contiguous-span fetch (§4).
* `scripts/g5_near_duplicate_audit.py`: decode+pHash in one 8-thread pass (was three full decodes
  per image), 8-thread preprocessing feeding 64-image GPU batches, fp16 autocast, and progress
  lines with rate/ETA on every stage. Measured effect: pHash 305–313 images/s; embeddings 18 → 53
  images/s; full H-2 in under an hour instead of >4 h. Thresholds, stages, blocking and verdict rules are
  byte-identical to the frozen spec.

## Checks run in this order

```text
pytest tests/test_rhan_atlas_g5_holdout_chain.py tests/test_rhan_atlas_holdout_readiness.py \
      tests/test_rhan_atlas_holdout.py -q   -> 24 passed
gpg --list-packets round-trip (fixture)      -> AES-256 confirmed, tamper refused
Stage A/B/C control validation on dev images -> recorded previously
H-2 execution                                -> COMPLETED, coverage exact, 0 decode failures
H-2 artifact re-check                        -> blank-frame audit above (independent pixel pass)
```

No commits were made; the working tree contains the new artifacts plus the previously tracked
modifications.

---

# Addendum — G5-H2-AMENDMENT-01 (run 2026-11-30)

## Amendment status — SIGNED and EXECUTED (ACTUAL)

- Amendment file: `RHAN-ATLAS/14_VALIDATION/G5_H2_AMENDMENT_01.json`
  (schema `rhan-atlas/g5-h2-amendment/v1`, status `SIGNED`).
- Owner: FerrariKazu — approval `Kazu`, date 2026-11-30.
- Independent custodian: Youssef Mekky — acceptance `Mekky`, date 2026-11-30.
- Predicate: after canonical RGB decoding, a frame is single-valued iff the number of
  unique RGB pixel values is exactly one (exact test; no threshold introduced).
- Scope: Stages A and B comparison inputs only. Thresholds, Stage C geometry, pair
  matching, transitive closure, reservation, category requirements and downstream
  evaluation data unchanged.

## Amended audit artifact — ACTUAL

- New artifact: `RHAN-ATLAS/14_VALIDATION/G5_NEAR_DUPLICATE_AUDIT_AMENDMENT_01.json`
  (12 MB, schema `rhan-atlas/g5-near-duplicate-audit/v2`, status `COMPLETED`).
- Original artifact preserved unchanged: `G5_NEAR_DUPLICATE_AUDIT.json`,
  root `acb8266f599e81e919d2e6292c21c323cab0529f8573ab338d7f8010b05b6a5f`.
- Amended audit root: `c017785fcc13d40d69441ac1ace953917ae909b9ce6e71e9cba695a8d20efee4`
  (recomputes; `verify_audit_record` passes).
- `audit_id`: `h2-40ea9012584714c1`. Binds the original root and the amendment file.
- Custodian: Youssef Mekky (independent). `masks_or_annotations_read: false`.

### Coverage and integrity (amended run)

- Candidate: 316 sequences, 2,040/2,040 frames, 0 decode failures.
- Reference: 1,019 sequences, 174,098/174,098 frames, 0 decode failures.
- Frame coverage exact on both sides.

### Single-valued (non-evidential) frames

- Candidate: 344 of 2,040 frames (16.9%); across all 10 categories.
- Reference: 176 of 174,098 frames (0.1%).
- These frames remain in the acquired dataset, inventory, coverage counts and hash records.
- They were excluded from Stage A pHash and Stage B DINOv2 comparison inputs only.
- Evidence-bearing frames per candidate sequence: 1,696 total; minimum per sequence 1;
  **zero** sequences with zero evidence-bearing frames (no unassessable sequences).

### Stage results (amended run)

- Stage A pHash: candidate×reference 12,078 pairs within Hamming ≤8;
  candidate×candidate 1,414.
- Stage B DINOv2: candidate×reference 13,462 pairs with cosine ≥0.90.
- Stage C (review band 18,512 pairs): 265 confirmed_flag, 18,247 cleared_by_stage_c.
  Stage C rules unchanged.

### Review-pair dispositions and unresolved count

- `review_band_pairs`: 18,512; `review_dispositions`: 18,512.
- `confirmed_flag`: 265; `cleared_by_stage_c`: 18,247.
- `unresolved_pairs`: 0.

### Final verdicts (amended run)

- Clean sequences: 289.
- Excluded sequences: 27.
- Unassessable sequences: 0.
- Total candidate sequences: 316.
- `h3_ready`: true.

Per-category surviving (clean) counts:

| Category | Clean | Excluded | Total |
|---|---:|---:|---:|
| apple | 28 | 2 | 30 |
| banana | 35 | 5 | 40 |
| bottle | 30 | 0 | 30 |
| bowl | 7 | 3 | 10 |
| cake | 35 | 3 | 38 |
| cup | 38 | 2 | 40 |
| donut | 14 | 4 | 18 |
| orange | 33 | 7 | 40 |
| sandwich | 29 | 1 | 30 |
| vase | 40 | 0 | 40 |

Note: bowl survives with 7 sequences, below ten. Per the frozen specification (§9), this
triggers the D-14 reopen clause as a pre-registered consequence; it is **not** a reason to
relax a threshold. H-3 is not blocked by the amendment (zero unassessable sequences,
zero unresolved pairs), but the bowl count must be reported to the owner before sealing.

The 27 excluded sequences are real-content exclusions (orange 7, banana 5, donut 4,
bowl 3, cake 3, cup 2, apple 2, sandwich 1); the 290 sequences that were previously
excluded only by blank↔blank confirmations now survive.

## Readiness

- Acceptance conditions of G5-H2-AMENDMENT-01: all passed (zero unassessable sequences,
  zero unresolved pairs, original artifact preserved, thresholds unchanged, reservation
  unchanged, coverage exact).
- **Readiness for H-3 is reported. H-3 and H-4 are NOT executed; explicit authorization
  is required.**
- No training, calibration, label/mask access, threshold change, gate promotion or commit
  was performed. The working tree remains uncommitted.

---

# Addendum — H-3 seal and H-4 custody receipt (executed 2026-12-01)

## Authorization — ACTUAL

- Owner authorization dated 2026-11-30 authorizes H-3 (seal exactly the amended H-2 clean
  candidate population) and H-4 (encrypt the sealed archive and issue the custody receipt under
  Youssef Mekky's independent custody).
- D-14 constraints accepted: retain all ten categories, do not discard bowl, do not relax
  similarity thresholds or the +0.10 AP50 margin, do not admit excluded many-view sequences, do
  not manufacture observations or alter observed counts. Statistical feasibility remains
  unresolved; this authorization does not establish confirmatory power or authorize holdout
  opening.
- **H-3 validation-rule vs D-14 conflict check: no conflict.** The H-3 path requires category
  membership in the ten bound categories and agreement with the audit's clean counts, but imposes
  no minimum, maximum, or equal per-category count. Bowl's seven surviving sequences are sealed
  unchanged.

## H-3 seal — ACTUAL

- Artifact: `RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_SEALED.json`
  (schema `rhan-sealed-holdout/v1`, `status: sealed`).
- Custodian: Youssef Mekky. Selection commitment: `fab2fa6bd5c1489f1bb948b8d192c4d02ea2e5171ae743fe9d5dcf85da1c7aad`
  (the signed H-0 root).
- Sealed population: **289 sequences / 1,836 frames**, exactly the amended H-2 clean inventory.
- `seal_sha256`: `209b95dc8f5745890a52b73c53c5fcc3a3a7ac3d63fabcd9805b615213e6b8fb`
  (`verify_sealed_holdout` passes).
- Bound audit root: `c017785fcc13d40d69441ac1ace953917ae909b9ce6e71e9cba695a8d20efee4`.
- Original H-2 artifact preserved unchanged:`G5_NEAR_DUPLICATE_AUDIT.json`,
  root `acb8266f599e81e919d2e6292c21c323cab0529f8573ab338d7f8010b05b6a5f` (recomputes).
- Zero unassessable sequences, zero unresolved pairs, zero excluded sequences admitted.

The sealed sequence counts by category are the amended audit's clean counts:

| Category | Sealed sequences | Sealed frames |
|---|---:|---:|
| apple | 28 | 159 |
| banana | 35 | 215 |
| bottle | 30 | 212 |
| bowl | 7 | 52 |
| cake | 35 | 220 |
| cup | 38 | 236 |
| donut | 14 | 85 |
| orange | 33 | 203 |
| sandwich | 29 | 195 |
| vase | 40 | 259 |
| **Total** | **289** | **1,836** |

### Disclosed validator correction (not a rule change)

The first H-3 attempt refused with *"clean rows disagree with the audit's clean counts by
category"*. The cause was a granularity defect in `scripts/seal_holdout.py`: `clean_rows` lists
every clean **frame** (1,836), while `clean_counts_by_category` counts clean **sequences** (289),
so the equality could only pass for one-frame-per-sequence data (which is why the synthetic chain
fixture masked it). The check was corrected to compare unique sequences per category against
`clean_counts_by_category` and to require exact `(sequence_id, frame_id, category)` equality with
`clean_image_inventory`. This preserves and tightens the intended invariant; it changes no
threshold, category requirement, reservation rule, Stage C rule, closure rule, or D-14 allowance.
It was a script defect, **not** a D-14 conflict, and it is reported here rather than silently
applied.

## H-4 custody receipt — ACTUAL

- Encrypted archive: `/tmp/h4_custody/h4_archive.tar.gz.gpg`,
  SHA-256 `cede2cfb5b3410aa8913212b473818080213cf8505e6f6b9b97cb6ad54ebb797`,
  size 131,506,013 bytes.
- Encryption: GPG symmetric **AES-256** (cipher 9), verified by `gpg --list-packets` without the
  passphrase; `listing_sha256: f910f75046295db3d16b6a2009e0d0b03226b1bb29cbf6be814437095ef06953`.
- Recovery verification: **1,836 / 1,836 files**, 0 hash mismatches, 0 missing, 0 unexpected,
  289 sequences verified; no reference images, excluded candidates, masks, annotations, or depth
  data present.
- Receipt: `RHAN-ATLAS/14_VALIDATION/G5_H4_CUSTODY_RECEIPT.json`,
  `status: CUSTODY_RECEIPT_RECORDED`,
  `receipt_sha256: 8411e6c0ad011f8f69d2a704b9566ade0f333a41c8b24f25c56c16f5d15e0c1d`
  (recomputes).
- Binding: H-0 `fab2fa6b…1c7aad`; H-1 `65d35661…302266`; H-2 root `c017785f…0efee4`;
  H-2 clean inventory `2cd9df7a…602efe` (1,836 frames); H-3 seal `209b95dc…e6b8fb`;
  H-3 rows `4d02a095…c02ee`; archive `cede2cfb…bb797`.
- Plaintext: `erasure_guarantee: not_claimed`; retirement is custodian-attested.

**Passphrase custody limitation (must be closed before H-7/H-8).** The encrypt/decrypt round trip
used a locally generated passphrase held only in a 0600 file outside the repository
(`/tmp/h4_custody/passphrase.txt`); it is not in the repository, any `.env`, or any committed
configuration. Youssef Mekky must take possession of the archive and passphrase, and the local
passphrase file must be removed from this machine, before H-7 preregistration and H-8 opening. The
receipt records the intended custodian-only model; the physical handoff is an operational step,
not a cryptographic defect in the receipt's bindings.

## Checks run

```text
python3 -m py_compile scripts/seal_holdout.py                       -> ok
H-3 seal + verify_sealed_holdout                                    -> sealed, 289 / 1,836
H-4 receipt + recovery verification                                 -> 1,836 / 1,836, 0 mismatches
pytest tests/test_rhan_atlas_g5_holdout_chain.py -q                 -> 5 passed
pytest tests/test_rhan_atlas_g5_single_valued_frames.py -q          -> 8 passed
original H-2 root recompute                                         -> acb8266f…5b6a5f
amended H-2 root verify_audit_record                                -> c017785f…0efee4
```

## Boundaries

- No training, calibration, label or mask access, threshold change, gate promotion, holdout
  opening, or Git commit was performed. The working tree remains uncommitted.
- H-7 preregistration, H-8 holdout opening, and the development-only statistical feasibility
  analysis remain unexecuted and require their own authorization; the seven bowl sequences are
  not assumed sufficient for confirmatory power.
