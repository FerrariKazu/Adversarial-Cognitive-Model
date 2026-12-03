# G5 Supervision Acquisition — Status and Blocker Record (Stage 5)

**Status:** **BLOCKED** — no annotation-acquisition authorization exists; no masks are held locally ·
**G5 NOT RUN** · **No acquisition performed** · **Date:** 2026-11-27

Stage 5 requires masks, hash-verified acquisition, annotation-to-frame matching, mask-derived boxes
under a frozen threshold, native-vs-derived provenance, content-addressed manifests, sequence-disjoint
split verification, duplicate auditing, and preserved excluded partitions. The deterministic
machinery for all of that now exists and is tested. The data does not exist, and **may not be
acquired**: there is no record authorizing annotation or mask acquisition for any subject.

This document records the exact blocker, the local inventory, the prepared tooling, the candidate
rule, and what would run if the authorization were granted.

---

## 1. Local supervision inventory

| Location | Contents | Usable as G5 supervision? |
|---|---|---|
| `data/co3d/stage1b_images` | 767 JPEGs (apple, bottle) | **No** — images only; no boxes, no masks, no annotations |
| `data/co3d/banana_extracted/banana` | `LICENSE`, eval batches, set lists, `frame_annotations.jgz`, `sequence_annotations.jgz` | **No** — annotations are metadata (2D boxes/pose/depth paths); **no masks** and **no images**; no banana manifest and no banana authorization (D-01 not granted) |
| `research/stage1d_m4_dataset_v1/sealed_test_manifest.json` | `{"status": "not_constructed"}` | **No** — no population exists |
| elsewhere in the repo | nothing matching `*.png`/`*.npy` mask stores for CO3D | — |

No mask archive has ever been downloaded. The Stage 1C and Stage 1D authorizations cover images and
features; neither mentions annotations or masks. CO3D v2 annotations are licensed data subject to the
same CC BY-NC 4.0 terms and the project's separate no-redistribution policy.

---

## 2. The exact blocker

| Requirement | State | Reference |
|---|---|---|
| Authorization to acquire annotations/masks | **NOT RECORDED** | `G5_EXTERNAL_AUTHORIZATION_AUDIT.md` §3, R-02 |
| A frozen mask→box threshold | **NOT FROZEN** — candidate only | this document §3 |
| Data-use approval that covers supervised development | **PARTIAL / CONFLICTED** (D-01, R-01) | audit §2.1 |
| Storage budget for masks and manifests | **NONE** — Stage 1C headroom ≈ 99.8 MB | audit §2.4 |
| Banana admission | **PENDING** (D-01) | ADR-016 review, Priority 2 |

The gate is enforced in code: `require_acquisition_authorization()` raises `AuthorizationBlocked`
before any network access, and a `dataset_licensing` or `data_use` record does not satisfy it
(`test_license_or_manifest_does_not_satisfy_the_gate`). There is no override flag.

---

## 3. Candidate box-derivation rule (not frozen)

```text
name                mask-bbox-v1
mask_threshold      0.5  (strict: pixel included iff value > 0.5)
min_area_px         1
coordinates         xyxy, half-open (x1, y1 exclusive)
provenance          always "derived"; native boxes, if any, keep "native"
frozen              False
```

Why it is not frozen: freezing a threshold is an owner decision, and there is nothing to apply it to.
The Stage 2 process shows why the distinction matters — a threshold that the evaluator silently
changes is indistinguishable from a protocol change. `BoxDerivationRule.require_frozen()` raises
`SupervisionUnavailable` while `frozen=False`, so no code path can quietly treat the candidate as
normative.

Two provenance rules are already enforced by `AnnotationRecord`:

- a derived box **must** carry the rule's SHA-256 (`rule_sha256`);
- the only accepted provenance values are `native` and `derived`, so a mask-derived box cannot be
  relabelled as an original annotation.

---

## 4. Prepared tooling (tested, not executed)

`rhan_atlas/data/annotation_pipeline.py` — 18 tests in `tests/test_rhan_atlas_annotation_pipeline.py`,
all passing:

| Step | Function | Behaviour |
|---|---|---|
| Derive a box from a mask | `derive_box` | 2-D numeric mask in [0,1]; rejects NaN, out-of-range values, empty masks, degenerate results; returns tight half-open box, area, mask shape, provenance, rule + rule hash |
| Verify mask bytes | `verify_mask_hash` | SHA-256 comparison; mismatch raises |
| Record supervision | `AnnotationRecord` | requires non-null `sequence_id` **and** `frame_id` (S-11), valid partition, non-degenerate box, 64-hex hashes, source |
| Match to frames | `match_annotations_to_frames` | requires exactly one annotation per frozen frame; missing supervision raises `SupervisionUnavailable` (never an empty box); orphan or duplicate annotations raise |
| Build a manifest | `build_annotation_manifest` | sorted records + subject + partitions + exclusions + schema → canonical root SHA-256; refuses an empty manifest, an excluded sequence present as included, or a sequence-disjoint violation |
| Verify a manifest | `verify_annotation_manifest` | re-validates every record and recomputes the root |
| Split audit | `audit_sequence_disjoint_splits` | reports every pair of partitions sharing a sequence |
| Duplicate audit | `audit_duplicate_content` | duplicate frame keys; content duplicates split into cross-partition (leakage) and within-partition |
| Exclusions | manifest parameter | excluded sequences are recorded in the payload (and in the root hash) and cannot appear as included |
| Authorization gate | `require_acquisition_authorization` | subject-specific; fails closed |
| Persist | `write_manifest` | atomic write, returns file SHA-256 |

No CLI was built, because a CLI whose only behaviour is to fail the authorization check is not a
deliverable. The functions are the contract; the tests are the evidence that the pipeline would
behave deterministically once data exists.

---

## 5. What would run after authorization

1. Record the R-02 grant in `G5_AUTHORIZATION_REGISTRY.json`; confirm subject `co3d-development`
   (and a separate subject for banana if D-01 is granted).
2. Call `require_acquisition_authorization(registry, subject=...)` — the only way past step 1.
3. Acquire **only** the frozen annotation/mask members for the authorized sequences, recording source
   archive, byte range, ETag, SHA-256 and CRC-32 per member; write to the approved storage location.
4. Verify every mask hash with `verify_mask_hash`; any mismatch aborts the run.
5. Derive boxes with the **approved** rule (`frozen=True`), not the candidate.
6. Match annotations to the frozen frame list with `match_annotations_to_frames`; missing frames
   abort (no empty boxes).
7. Build the manifest with `build_annotation_manifest`, including exclusions; record the root hash and
   the rule hash.
8. Run `audit_sequence_disjoint_splits` and `audit_duplicate_content`; any cross-partition duplicate
   aborts.
9. Store the manifest under `research/` with its file hash; add it to the evidence registry.

None of steps 3–9 has been executed. Nothing was downloaded. No synthetic mask is presented as
supervision.

---

## 6. Guardrail checks performed

| Guardrail | Result |
|---|---|
| No labels, boxes, or provenance invented | **PASS** — no records created; candidate rule marked unfrozen |
| Banana has its own manifest + authorization requirement | **PASS** — banana is a distinct subject; no banana manifest exists; D-01 pending |
| No uCO3D without its own ADR | **PASS** — no uCO3D data or code path; D-11 pending and not needed for G5 |
| A manifest is not permission | **PASS** — enforced by `require_acquisition_authorization`, tested |
| Frozen threshold not silently chosen | **PASS** — `require_frozen()` raises while the rule is a candidate |
| Native vs derived distinguished | **PASS** — schema-level, tested |

---

## 7. Exit criteria

Stage 5 completes only when:

1. R-02 (or an equivalent) is recorded and `annotation_acquisition` is `granted` for the subject;
2. masks are acquired with per-member hashes and stored within an approved budget;
3. the mask→box rule is approved and `frozen=True`;
4. a manifest with a recorded root hash exists and passes split, duplicate, and exclusion audits;
5. the manifest is registered in the evidence registry and referenced by the preregistration draft.

Until 1–5, Stage 5 is **BLOCKED**, Stage 7 cannot run its pilot, and Stage 8 has no supervision.

---

## Provenance

- Authorization audit: `14_VALIDATION/G5_EXTERNAL_AUTHORIZATION_AUDIT.md` §3, R-02.
- Blockers: `WAVE_03_G5_EXTERNAL_BLOCKERS.md` B-02…B-04, B-09.
- Tooling: `rhan_atlas/data/annotation_pipeline.py`; 18 tests passing.
- Local inventory: `data/co3d/stage1b_images`, `data/co3d/banana_extracted/banana`.
- No acquisition. No commit. G5 NOT RUN.
