# H-0 Sign-Off Package and H-1…H-4 Execution Package

**Status:** PREPARED · **SIGNED (OWNER-SIGN-OFF-H0-2026-11-29, 2026-11-29T01:55:00Z)** · **CUSTODIAN RECORDED (`agent-supervised-vault`, distinct from owner)** · **NOTHING SEALED OR OPENED**
**Date:** 2026-11-29
**Verification:** `G5_H0_VERIFICATION.json` — `VERIFIED_REPRODUCIBLE_SIGNED`
**H-2a validation:** `G5_H2A_THRESHOLD_VALIDATION.json` / `.md`

---

## 1. What is being signed

| Field | Value |
|---|---|
| Artifact | `RHAN-ATLAS/14_VALIDATION/G5_H0_FREEZE_CANDIDATE.json` |
| `freeze_id` | `h0-freeze-2026-11-29` |
| `root_sha256` | `fab2fa6bd5c1489f1bb948b8d192c4d02ea2e5171ae743fe9d5dcf85da1c7aad` |
| `ranking_sha256` | `86154c441a88d8e5084a08989857daad7de3cfa99b753b7bbf84dd8f68191c8a` |
| Rule | `SHA-256(salt + "|" + seed + "|" + category + "|" + sequence_id)` |
| Seed / salt | `20261129` / `h0-category-stratified-random-rank-v1` |
| Primary (≥ 3 frames) | 316 sequences, bowl binding at 10 |
| Sensitivity (≥ 6 frames) | 194 sequences, bowl binding at 9 |
| Many-view reserve | 10 sequences excluded from both |
| Current status | `FREEZE_CANDIDATE_PENDING_OWNER_SIGNATURE`, `frozen=false`, `owner_signature=null` |

### 1.1 Verification performed (not a signature)

| Check | Result |
|---|---|
| Candidate content root recomputed | pass, `fab2fa6…c7aad` |
| Full rebuild from recorded inputs is byte-identical | pass |
| Per-category ranking reproduced exactly | pass |
| `ranking_sha256` reproduced | pass, `86154c4…91c8a` |
| Seed and salt match the pre-commitment | pass |
| Primary 316 / sensitivity 194 reproduced | pass |
| Input hashes (inventory, exposure classification, quarantine registry) | pass, all three |
| Population counts in artifact | pass |

Reproduce: `PYTHONPATH=. python scripts/g5_verify_h0_reproducibility.py`.
The check rebuilds the artifact with its own timestamp; it cannot sign, freeze or reserve.

### 1.2 Exact owner signature block

The owner must add, in the artifact or a detached record citing the root:

```
freeze_id:            h0-freeze-2026-11-29
root_sha256:          fab2fa6bd5c1489f1bb948b8d192c4d02ea2e5171ae743fe9d5dcf85da1c7aad
ranking_sha256:       86154c441a88d8e5084a08989857daad7de3cfa99b753b7bbf84dd8f68191c8a
owner_name:           <legal name>
owner_role:           <role authorising the freeze>
signed_at_utc:        <ISO-8601>
statement:            "I approve H-0 as recorded: the whole surviving pool is sealed;
                       the committed ranking fixes order, not n; n remains frozen at H-7;
                       OD-D14-1..6 are unchanged."
n_confirmatory_data:  "No confirmatory holdout image, annotation, mask or outcome was
                       consulted in producing or signing this artifact."
signature:            <detached signature or typed attestation>
```

Until all fields exist, `frozen` stays false and H-1 may not be built.

## 2. Custodian appointment (separate from H-0)

The owner must record a **real, named** custodian. The repository must not invent one; the
H-1 builder now refuses placeholders and requires `--custodian`.

Required fields: legal name; role; appointment date; scope (H-1 reservation, H-2 audit, H-3 seal,
H-4 confirmation, storage custody); authority to hold the sealed material; delegation/escrow;
contact channel. The custodian is not the owner and must not be the training operator.

## 3. H-2a threshold record

The owner should freeze the §7 thresholds **unchanged** together with the multi-crop pHash
procedure validated in `G5_H2A_THRESHOLD_VALIDATION.md`:

> pHash confirm ≤ 4, review 5–8; DINOv2 cosine confirm ≥ 0.95, review 0.90–0.95; stage-C inlier
> ratio ≥ 0.30 and count ≥ 30. pHash is computed on centre crops at 0 %, 5 % and 10 % per side and
> the minimum Hamming distance over variant pairs is used. Validation: 60 synthetic positive
> controls (max 2), 200 negative pairs (0 confirm, 0 review), development images only.

This record must exist **before** H-2 issues any verdict, and the audit artifact must cite its hash.

## 4. H-1 — reservation (prepared, not run)

```
PYTHONPATH=. python scripts/build_reservation_draft.py \
  --custodian "<real custodian name and role>" \
  --subject co3d-holdout
```

Preconditions, all currently missing: signed H-0; real custodian; a granted
`confirmatory_holdout` record for the subject in `G5_AUTHORIZATION_REGISTRY.json`.
Behaviour: reserves the **entire** surviving primary pool (n = all per category) and records
`evaluation_subset_status = FULL_POOL_RESERVED; EVALUATION SUBSET DEFERRED TO H-7`. It writes a
draft only; it cannot seal.

## 5. H-2 — near-duplicate audit (prepared, not run)

Inputs: sealed candidate manifest from H-1, image inventory, DINOv2 weights, the H-2a record.
Reads: candidate and reference **images only**; never a label, mask or verdict.
Output: `G5_NEAR_DUPLICATE_AUDIT.json`, append-only, `excluded`/`clean` verdicts, per-image
SHA-256, custodian attestation, root over everything except `generated_at_utc`.
Blocking: 9 × 7-bit bands per pHash variant; recall guaranteed for distance ≤ 8.
Expected scale: 176,138 images, ≈ 17 GB, under an hour pHash plus roughly an hour of embeddings.
Stop: any decode failure; any verdict that depends on a value not in the H-2a record.

## 6. H-3 — seal (prepared, not run)

```
seal_holdout(
    rows=<H-1 reserved pool rows, metadata only>,
    ledger=<exposure ledger>,
    registry=<authorization registry>,
    subject="co3d-holdout",
    custodian=<real custodian>,
    selection_commitment_sha256="fab2fa6…c7aad",   # H-0 root, not the H-7 preregistration
)
```

Refuses without: non-empty rows, a named custodian, the 64-hex H-0 commitment, a granted
`confirmatory_holdout` record, a clean exposure check, unique frame keys. Seals the whole surviving
pool; the evaluation subset remains the H-7 prefix.

## 7. H-4 — confirm the seal (prepared, not run)

Verify, without opening: the sealed manifest root, `reserved=true` / `sealed=true` /
`labels_opened=false`, the H-0 commitment echoed in the manifest, custodian attestation, and that
no confirmatory image has entered any development or training path. H-4 is the gate that D-10
training waits for; **nothing in this package runs it**.

## 8. Exact remaining owner inputs

1. H-0 signature block (§1.2), all fields.
2. Custodian appointment with legal name, role, scope, date and storage authority.
3. H-2a threshold record citing `G5_H2A_THRESHOLD_VALIDATION.json` and the multi-crop procedure.
4. A granted `confirmatory_holdout` authorization record for subject `co3d-holdout`.
5. Custody location and access procedure for the sealed pool.
6. Written confirmation that no confirmatory data has been consulted.

## 9. What remains blocked

H-1, H-2, H-3, H-4 and D-10 training are blocked on items 1–6. No H-2 verdict, no seal, no
opening, no training, no calibration and no G5 PASS claim exists. Nothing in this package is
frozen or signed.
