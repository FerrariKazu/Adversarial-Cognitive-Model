# G5 H-1 / H-2 / H-3 / H-4 Readiness Verification

**Date:** 2026-11-29
**Owner:** FerrariKazu
**Custodian:** **UNASSIGNED** (`G5_CUSTODY_IDENTITY.json`, `custodian: null`)
**Status:** `H0_SIGNED · R04_GRANTED · H2A_FROZEN · H1_BLOCKED · NOTHING ACQUIRED · NOTHING SEALED`
**Scope:** verified the execution machinery for H-1…H-4 without running the real audit, without
training, without calibrating, without opening the holdout, and without committing. No architecture
or threshold was changed.

---

## 1. H-1 — actual status: **NOT EXECUTED**

H-1 is **blocked**, not pending. There is no reservation, only a blocked draft:

| Field | Value |
|---|---|
| File | `RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_RESERVATION_DRAFT.json` |
| `status` | `RESERVATION_DRAFT_CUSTODIAN_UNASSIGNED` |
| `reserved` | `false` |
| `custodian` | `null` (`UNASSIGNED`) |
| `blocking_conditions` | `["custodian_unassigned"]` |
| `per_category` | 316 sequences: apple 30, banana 40, bottle 30, bowl 10, cake 38, cup 40, donut 18, orange 40, sandwich 30, vase 40 |
| `selection_commitment_sha256` | `fab2fa6bd5c1489f1bb948b8d192c4d02ea2e5171ae743fe9d5dcf85da1c7aad` (signed H-0) |
| `reservation_sha256` | `ae4aed1e7aa02ceeb41050a75e2c393c2ecfcd9358adb91451226cd77b18c632` |

The draft is **not** a reservation and no component treats it as one. `verify_reservation_record`
refuses it at the first check (`status != RESERVED`). The previously recorded draft hash
`d2a0db34…3f122` is void; the entry that produced it is superseded by the correction row in
`G5_HOLDOUT_ACCESS_LOG.md` (2026-11-29T07:10:00Z).

Executing H-1 requires a named person who is not the owner, recorded in the custody identity file,
and then:

```bash
python scripts/build_reservation_draft.py --mode execute --custodian "<name>"
# writes RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_RESERVATION.json  (reserved: true)
```

Refusals verified by test: owner as custodian, placeholder names (for example unassigned or blank),
`agent`+`supervised` vault labels, a custodian that does not match the identity record, a draft
record, a missing grant, a missing signed H-0, and a non-recomputing hash.

## 2. Image acquisition — commands and storage

Nothing is acquired. `data/co3d/candidate/` and `data/co3d/reference/` do not exist and no frame
inventory exists.

Both sides are acquired with a fail-closed script (`scripts/download_holdout.py`). It refuses the
draft reservation, refuses owner/placeholder custodians, removes the former `--force` bypass, and
exits non-zero if **any** sequence, frame or decode is incomplete. It writes
`<output>/<category>/<sequence>/<frame>.jpg`, the only layout the audit accepts.

```bash
# candidate side: the 316 reserved sequences
python scripts/download_holdout.py --side candidate \
    --reservation RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_RESERVATION.json \
    --custodian "<name>" \
    --frame-inventory data/co3d/frame_inventory.json \
    --output data/co3d/candidate \
    --manifest-output data/co3d/candidate_acquisition.json

# reference side: the 1,019 historically exposed sequences
python scripts/download_holdout.py --side reference \
    --reservation RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_RESERVATION.json \
    --custodian "<name>" \
    --frame-inventory data/co3d/frame_inventory.json \
    --output data/co3d/reference \
    --manifest-output data/co3d/reference_acquisition.json
```

`--frame-inventory` restricts the download to the annotated frames the audit binds to. Without it
the script acquires every image in the CD index and warns that the audit will refuse the candidate
side unless its inventory matches exactly. Run with `--dry-run` first for a sequence checklist.

**Storage** (measured mean 84 KB per CO3D JPEG in `research/stage1c_acquisition_v1/images`, 3,714
frames):

| Item | Size |
|---|---|
| Candidate bytes (2,040 frames) | ≈ 0.17 GB |
| Reference bytes (174,098 frames) | ≈ 14.6 GB (planning figure 17 GB) |
| Candidate staging + tarball + encrypted archive + recovery tree (custodian) | ≈ 1 GB |
| Peak working disk for a full audit | ≈ 16 GB |
| CD indexes (`research/stage1c_acquisition_v1`) | already local |

## 3. H-2 — end-to-end execution verified on fixtures

`scripts/g5_near_duplicate_audit.py` was rewritten and exercised end-to-end. It refuses unless the
H-1 reservation is executed and bound to the signed H-0, the custodian is independent, the
candidate tree covers exactly the reserved sequences, the reference tree covers exactly the
ledger's exposed sequences, and the frame inventory matches frame-for-frame.

Before (fixture, old runner): a *different* image at cosine 0.9928 was excluded, candidate and
reference coverage were not bound to H-1/H-0, review-band comparisons had no disposition record,
there was no root hash and no candidate-candidate closure, and layout/category were guessed from
paths.

After (fixture, `tests/test_rhan_atlas_g5_holdout_chain.py`):

* Stage A — an exact copy of a reference frame is excluded at `phash_confirm` (distance 0).
* Stage A review band — a rotated copy reaches distance 6, routes to Stage C, and is excluded with
  `deciding_stage: stage_c` (575 inliers, ratio > 0.30).
* Stage A review band, Stage C not confirming — a low-resolution variant reaches distance 6,
  yields 14 inliers (< 30), and the pair is recorded as `cleared_by_stage_c`; the sequence stays
  `clean`.
* `review_band_pairs == len(review_dispositions)`, every disposition is `confirmed_flag` or
  `cleared_by_stage_c`, `unresolved_pairs == 0`. An unresolved pair aborts before any artifact is
  written.
* Coverage fails closed: deleting one audited frame makes the run exit non-zero and write nothing.
* A blocked draft reservation makes the run exit non-zero with "not executed".
* Clean rows keep their category; the clean inventory hash and count recompute.

Artifact shape: `schema rhan-atlas/g5-near-duplicate-audit/v2`, `audit_id`, `generated_at_utc`,
`inputs` (H-0 commitment, H-1 reservation file + hash, ledger, threshold record, spec, frame
inventory, DINOv2 weights), `procedure` (all frozen parameters, library versions, implementation
hash, pair counts), `coverage` (checked vs expected counts both sides, `frame_coverage: exact`),
`matches` with deciding stage, `review_dispositions`, `exclusion_details` with closure depth,
`verdicts` (`clean`/`excluded` only), `unresolved_pairs`, `clean_image_inventory` +
`clean_rows` + their hash, and `root_sha256` over everything except `generated_at_utc`.

Category is preserved through the whole chain: audit clean rows → H-3 sealed rows → H-4 receipt.

## 4. H-3 — interface verified

`scripts/seal_holdout.py` now consumes the audit instead of a hand-written row list:

```bash
python scripts/seal_holdout.py \
    --h2-audit RHAN-ATLAS/14_VALIDATION/G5_NEAR_DUPLICATE_AUDIT.json \
    --reservation RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_RESERVATION.json \
    --custodian "<name>" \
    --output RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_SEALED.json
```

It refuses when the audit is incomplete, has an unresolved pair, lacks a review disposition, is not
frame-exact, is not attested by this custodian, was run against another reservation or another H-0,
when clean rows disagree with `clean_counts_by_category`, when the clean inventory hash does not
recompute, when a row has no bound category or no frame identity, when the sealed sequence set
differs from the surviving set (subset seals are refused), or when the custodian is the owner or the
owner-executed reservation. Verified by test: the sealed rows are exactly the audit's surviving
sequences, category-bearing, and bound to the H-0 commitment.

## 5. Custody identity correction

`RHAN-ATLAS/14_VALIDATION/G5_CUSTODY_IDENTITY.json` externalises custody: owner `FerrariKazu`
(`project_owner`), `custodian: null`, `custodian_status: UNASSIGNED`, plus the requirements and a
correction record naming the superseded H-1 entry. `require_independent_custodian` refuses:

* the owner (case-insensitive) — "the project owner and may not act as custodian";
* placeholders `tbd / unassigned / custodian / none / n/a / placeholder`;
* any label containing both `agent` and `supervised`;
* any name that does not match the recorded custodian, or a record with `custodian: null`.

H-2, H-3 and H-4 all call it before doing anything else, so none of them can run under the current
identity record.

## 6. H-4 — encryption and recovery verified

`scripts/h4_custody_receipt.py` verifies the archive on the custodian's **recovered** tree and never
asks for or handles the passphrase.

Verified on a fixture (GPG 2.2.27 available locally; `age` is not installed and is no longer used):

* The archive is checked with `gpg --list-packets` (no passphrase): it must contain a
  `symkey enc packet` and `cipher 9` (AES-256), and must not mix public-key and symmetric
  encryption. The listing hash is recorded.
* The recovered tree must contain **exactly** the H-2 surviving-image manifest: every
  `path` present, every SHA-256 equal, no missing files, no extras, no non-image files, and no
  `masks` / `annotations` / `labels` / `depths` directories. Any sequence outside the sealed set, or
  any sequence in the exposure ledger (i.e. a reference image), refuses the receipt.
* Tampering with one recovered byte after a successful receipt produced a refusal
  (`hash mismatch`) — recovery verification is re-run, not cached.
* The receipt binds: H-0 commitment, H-1 reservation hash and file hash, H-2 audit root and file
  hash, H-2 clean-inventory hash and count, H-3 seal hash, sealed file hash, sealed rows hash,
  archive SHA-256 and size, encryption record, recovery record, and the plaintext statement. It is
  refused if the archive is missing or if the sealed rows differ from the audited image manifest.

## 7. GPG symmetric AES-256 is acceptable

AES-256 via GPG is accepted because both properties that matter are checked, not asserted:
integrity (the archive hash plus per-file SHA-256 after recovery) and recovery (the custodian
actually decrypts and the verifier re-hashes every byte). Key custody is what makes it a custody
boundary: the passphrase is custodian-only, off this machine, never in the repo, never in `.env`,
and never passed to the agent. The receipt records these facts rather than depending on the cipher
choice alone.

## 8. Archive contents restriction

The archive may contain **only** the surviving candidate image bytes audited in H-2 — the exact
`clean_image_inventory` paths and hashes. Reference images, excluded candidates, masks, depth maps,
annotations and any other file are refused by the recovery check (exact member comparison, not a
subset check). The H-3 seal covers only candidate rows, and the H-4 receipt refuses a seal whose
rows differ from the audited inventory.

## 9. No erasure claims

`rm -rf` is deletion, not destruction. The receipt records
`plaintext.erasure_guarantee: "not_claimed"`, `retirement: "custodian_attested"`, and the reason
(SSD wear levelling, snapshots, filesystem journal). The custody workflow and access log say the
same. Nothing in the repo claims the plaintext is unrecoverable.

## 10. Mandatory custody receipt

H-4 is not complete without `RHAN-ATLAS/14_VALIDATION/G5_H4_CUSTODY_RECEIPT.json`. It is the only
artifact that ties the encrypted archive to the audited pixel set; without it there is no evidence
that the archive holds the surviving bytes rather than some other set. `receipt_sha256` covers the
whole receipt and is what the access log records.

## 11. Checks actually run

```bash
PYTHONPATH=. /tmp/rhan_f11_venv/bin/python -m pytest \
    tests/test_rhan_atlas_g5_holdout_chain.py -q          # 5 passed
PYTHONPATH=. /tmp/rhan_f11_venv/bin/python -m pytest \
    tests/test_rhan_atlas_holdout_readiness.py tests/test_rhan_atlas_holdout.py -q   # 19 passed
python scripts/download_holdout.py --side candidate ...   # exit 2, [BLOCKED] H-1 is not executed
python scripts/build_reservation_draft.py --mode execute --custodian FerrariKazu  # refused, exit 1
```

The H-2 fixture run loads the real DINOv2 ViT-B/14 weights and executes Stage A, B and C; the H-4
fixture performs a real GPG AES-256 encrypt/decrypt round trip. The real audit, the real seal and
the real archive were **not** run.

## 12. Limitations (must be resolved before the real audit)

1. **Stage C was never validated by H-2a.** H-2a froze and validated pHash and cosine thresholds
   only; the ORB/RANSAC rule has never been exercised on development data. It is now exercised on
   synthetic fixtures, but before the real run it must be sanity-checked on the two known
   same-object pairs (apple `12_108_643` / `12_104_640`, orange `120_14053_27893` /
   `120_14058_28338`) to confirm the rule flags them and that the inlier-ratio denominator behaves.
2. **Reference frame count — RESOLVED 2026-11-29.** 174,098 is the annotation-level population of the
   1,019 exposed sequences and is now enumerated frame-by-frame in
   `G5_REFERENCE_FRAME_INVENTORY.json` (root `c871c3a7…603c`, 1,019 sequences / 174,098 frames,
   per-sequence counts equal to the upstream metadata). The ledger's `union_frame_count: 8,545` is the
   local pixel exposure and is itself overstated: the three manifests give 8,000 unique keys, not
   8,545. See `G5_REFERENCE_INVENTORY_RECONCILIATION.md` §1–§3. The audit's reference set stays
   174,098; the 8,545 correction needs owner sign-off and is not applied.
3. **No real data was present.** Coverage, decode, layout and category binding were verified on
   fixtures only; the acquisition script's CD-index path was not exercised against the network.
4. **Reference-side categories** are taken from `G5_SEQUENCE_EXPOSURE_CLASSIFICATION.json`; if that
   file is absent or a sequence lacks a category, acquisition refuses rather than guessing.
5. Stage B is a confirmation filter over pHash-blocked pairs, not an independent recall path; a
   semantically similar pair that does not share a pHash band is never compared. This is the frozen
   design, and it is why Stage C is reachable only for pHash review-band pairs.

## 13. Remaining custodian actions, in order

1. Owner names an independent custodian; record it in `G5_CUSTODY_IDENTITY.json` (owner stays
   `FerrariKazu`).
2. Custodian executes H-1 (`--mode execute`), producing `G5_HOLDOUT_RESERVATION.json`.
3. Produce the annotated-frame inventory (`candidate` + `reference`) and reconcile the
   174,098 vs 8,545 reference-frame discrepancy.
4. Acquire both sides; both acquisition manifests must report `complete: true`.
5. Validate Stage C on the two known same-object pairs (development images only).
6. Run H-2; require `status: COMPLETED`, `unresolved_pairs: 0`, `frame_coverage: exact`.
7. Run H-3 from the audit; record the seal hash and audit root in the access log.
8. Custodian archives only the surviving bytes, encrypts with GPG AES-256, recovers, runs H-4, and
   records the archive hash and `receipt_sha256` in the access log.
9. Keep the passphrase off this machine; no erasure claim is recorded.
