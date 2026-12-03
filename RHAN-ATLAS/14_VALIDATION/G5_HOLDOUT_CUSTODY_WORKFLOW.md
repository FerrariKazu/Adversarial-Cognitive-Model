# G5 Holdout Custody Workflow

**Status:** `H0_SIGNED — R04_GRANTED — H2A_FROZEN — H1_BLOCKED_CUSTODIAN_UNASSIGNED — NOTHING ACQUIRED`  
**Last updated:** 2026-11-29T07:30:00Z  
**Owner:** FerrariKazu  
**Custodian:** **UNASSIGNED** (must be an independent person, never the owner)  
**Agent supervisor:** Antigravity (this agent instance)

---

> [!IMPORTANT]
> This document records the agreed custody model and step-by-step procedure for the RHAN-ATLAS G5 confirmatory holdout.
> It is **not** a normative specification document — the normative sources are `G5_EVALUATION_CONTRACT_V2_NORMATIVE.md` and the signed `G5_H0_FREEZE_CANDIDATE.md`.

---

## Custody Model

```
┌─────────────────────────────────────────────────────────────┐
│                     CUSTODY BOUNDARY                        │
│                                                             │
│  Holdout data (surviving candidate bytes only)               │
│  (CO3D sequences) ──► tar.gz ──► gpg -c AES256 ──► .tar.gz.gpg
│                                       ▲                     │
│                       Passphrase: custodian-only, off-machine
│                       Stored by the custodian, NOT in repo, │
│                       NOT in .env, NOT held by the owner     │
│                                                             │
│  Agent deny-list: .agent/rules/holdout_deny.md              │
│  blocks all reads/writes to holdout paths                   │
└─────────────────────────────────────────────────────────────┘
         ▲
         │  Anyone can verify the archive hash and that it is
         │  symmetric AES-256 (`gpg --list-packets`, no passphrase)
         │  Nobody but the custodian can decrypt before H-8
```

**Why the owner and the agent cannot be the custodian:**  
The owner is the beneficiary of the holdout, so an owner-held passphrase removes the custody
boundary entirely. The agent runs inside the owner's OS session with no independent credential
boundary, so an "agent-supervised vault" is not custody and is refused by
`require_independent_custodian`. True custody requires an independent person whose passphrase
lives off-machine, so that even an instructed agent physically cannot decrypt the archive.

The custody identity is externalised to `RHAN-ATLAS/14_VALIDATION/G5_CUSTODY_IDENTITY.json`. It
currently records `custodian: null` / `UNASSIGNED`, and every H-1/H-2/H-3/H-4 entry point refuses
that state.

---

## Step-by-Step Procedure

### H-0 ✅ Selection Commitment (COMPLETE)
- Owner signed `G5_H0_FREEZE_CANDIDATE.md` at 2026-11-29T01:55:00Z.
- Signature: `OWNER-SIGN-OFF-H0-2026-11-29`
- Root hash: `fab2fa6b…1c7aad`
- Ranking root: `86154c44…1c8a`
- Seed: `20261129`

### H-1 ⏳ Reservation (BLOCKED — custodian unassigned)
**Prerequisites:** R-04 `confirmatory_holdout` granted (done 2026-11-29), signed H-0 verification,
and a named **independent** custodian recorded in `G5_CUSTODY_IDENTITY.json`.  
**Draft (safe, currently the only permitted output):** `python3 scripts/build_reservation_draft.py`
writes `G5_HOLDOUT_RESERVATION_DRAFT.json` with `reserved: false` and the blocking condition.  
**Execute (custodian only):** `python3 scripts/build_reservation_draft.py --mode execute --custodian "<name>"`
writes `G5_HOLDOUT_RESERVATION.json` with `reserved: true`, `reserved_by` = custodian.  
**Gate:** H-2 and H-3 refuse any record that is not an executed reservation under the signed H-0.

### H-2 ⏳ Near-Duplicate Audit (BLOCKED — no executed reservation, no acquired images)
**Prerequisites:** executed H-1 reservation; complete candidate **and** reference image coverage
(see `G5_NEAR_DUPLICATE_AUDIT_SPEC.md` §2); frozen H-2a thresholds (done).  
**Acquire first** (fails closed, no `--force`):

```bash
python3 scripts/download_holdout.py --side candidate \
    --reservation RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_RESERVATION.json \
    --custodian "<name>" --frame-inventory data/co3d/frame_inventory.json \
    --output data/co3d/candidate --manifest-output data/co3d/candidate_acquisition.json
python3 scripts/download_holdout.py --side reference \
    --reservation RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_RESERVATION.json \
    --custodian "<name>" --frame-inventory data/co3d/frame_inventory.json \
    --output data/co3d/reference --manifest-output data/co3d/reference_acquisition.json
```

**Then the audit** (`scripts/g5_near_duplicate_audit.py`): verifies H-0/H-1, exact frame+sequence
coverage, full decode, then Stage A (63-bit multi-crop pHash, 9-band blocking), Stage B (DINOv2
cosine on blocked pairs), Stage C (ORB/RANSAC) for every review-band pair. Every review-band
comparison gets a recorded final disposition; an unresolved comparison aborts without writing.
Candidate-candidate links are audited so the exclusion closure cannot retain a duplicate chain.  
**Gate:** audit `status: COMPLETED`, `unresolved_pairs: 0`, `frame_coverage: exact`.

### H-3 ⏳ Survivor Sealing
**Action:** `python3 scripts/seal_holdout.py --h2-audit …/G5_NEAR_DUPLICATE_AUDIT.json` — rows come
from the audit's surviving-image inventory, so the seal covers exactly the audited images and
preserves each row's category.  
**Gate:** seal hash + audit root recorded in the access log; the seal refuses incomplete coverage,
any review pair without a disposition, and any audit not bound to this reservation and H-0.

### H-4 ⏳ Archiving + Encryption + Custody Receipt (custodian only)

**Archive exactly the surviving candidate bytes** — no reference images, no excluded candidates,
no masks or annotations. On the custodian's machine:

```bash
# 1. Create an encrypted archive from the surviving-image staging tree
#    (paths: <category>/<sequence_id>/<frame>.jpg, exactly the H-2 clean inventory)
tar czf holdout.tar.gz -C /path/to/encrypted_staging .
gpg --symmetric --cipher-algo AES256 -o holdout.tar.gz.gpg holdout.tar.gz

# 2. Verify the archive really is symmetric AES-256 (no passphrase needed)
gpg --list-packets holdout.tar.gz.gpg | grep -E 'symkey enc packet|cipher 9'

# 3. Recover it and let the verifier re-hash every byte
mkdir recovered && gpg -d holdout.tar.gz.gpg | tar xzf - -C recovered
python3 scripts/h4_custody_receipt.py --archive holdout.tar.gz.gpg \
    --recovered-root recovered \
    --reservation RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_RESERVATION.json \
    --h2-audit RHAN-ATLAS/14_VALIDATION/G5_NEAR_DUPLICATE_AUDIT.json \
    --sealed RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_SEALED.json \
    --custodian "<name>" --output RHAN-ATLAS/14_VALIDATION/G5_H4_CUSTODY_RECEIPT.json
```

The receipt is **mandatory** and binds H-0, H-1, H-2, H-3, the surviving-image manifest and the
archive hash, and records the verified recovery (expected/recovered counts, zero hash mismatches,
no reference/excluded images, no masks or annotations).

> [!WARNING]
> Plaintext retirement is custodian-attested; **no guaranteed-erasure claim is made**. `rm -rf`
is deletion, not destruction: SSD wear levelling, snapshots and filesystem journals can retain
copies. Use encrypted staging and record the limitation instead of asserting erasure.

> [!CAUTION]
> The passphrase must NEVER be stored in:
> - Any file in this repository
> - Any `.env` file on this machine  
> - Any agent-accessible configuration  
> Store it only in a password manager or hardware key that the **custodian** controls independently of the owner.

**After encryption:** Record the sha256 of `holdout.tar.gz.gpg` and the receipt hash in `G5_HOLDOUT_ACCESS_LOG.md` under "H-4 Sealed Hash."

### H-5 ⏳ Model Development (ongoing)
Normal development proceeds. The agent deny-list (`holdout_deny.md`) prevents accidental holdout access.  
**Verification:** Periodically run `sha256sum holdout.tar.gz.gpg` and confirm it matches the H-4 recorded hash in the custody receipt.

### H-6 ⏳ Evaluator Freeze
**Prerequisite:** `G5_EVALUATOR_FREEZE_CANDIDATE.json` is signed.  
**Action:** Lock the evaluation harness — no changes after this point.

### H-7 ⏳ Statistical Preregistration + Public Timestamp

**Prerequisite:** H-6 complete.

```bash
# Freeze preregistration JSON
python3 scripts/freeze_preregistration.py

# Publish public timestamp — choose ONE:
# Option A: OSF
#   Upload G5_PREREGISTRATION_DRAFT.json to OSF. Record URL.
# Option B: Git tag
git tag -a "g5-preregistration-frozen" -m "G5 preregistration frozen — $(date -u +%Y-%m-%dT%H:%M:%SZ)"
git push origin g5-preregistration-frozen
```

**Record** the OSF URL and/or git tag + commit SHA in `G5_HOLDOUT_ACCESS_LOG.md` under "H-7 Public Timestamp."

### H-8 ⏳ Single Authorised Opening

**Prerequisite:** H-7 public timestamp recorded in access log.

**To authorise opening, the owner must issue this exact trigger phrase in chat:**

```
HOLDOUT-OPEN-AUTHORISED — preregistration: <OSF-URL> — timestamp: <ISO8601>
```

**Agent action on receiving trigger:**
1. Verify the OSF URL matches the H-7 record.
2. Record the opening in `G5_HOLDOUT_ACCESS_LOG.md` before any data is read.
3. Custodian decrypts at the terminal: `gpg -d holdout.tar.gz.gpg | tar xzf - -C <opening-dir>`
4. Run evaluation harness.
5. Record outcome in access log.
6. Re-apply deny-list (agent must not access holdout after evaluation is complete).

---

## Current Blockers

| Blocker | Action required |
|---|---|
| No independent custodian assigned (`custodian: null`) | Owner names a custodian who is not the owner; recorded in `G5_CUSTODY_IDENTITY.json` |
| H-1 not executed (blocked draft only) | Custodian runs `build_reservation_draft.py --mode execute` |
| Candidate and reference images not acquired | Custodian acquires both sides with `download_holdout.py`; complete coverage is verified frame-by-frame |
| H-2 audit not run | Run `g5_near_duplicate_audit.py` after coverage is complete |
| No frame inventory exists | Produce the annotated-frame inventory the audit binds to |
| H-3 seal / H-4 archive / custody receipt not produced | Follow the H-3 and H-4 procedure above |
| Public preregistration timestamp missing | Required before H-8 |

---

## File Inventory

| File | Role |
|---|---|
| `.agent/rules/holdout_deny.md` | Agent access control — deny-list |
| `RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_ACCESS_LOG.md` | Append-only access record |
| `RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_POOL_DRAFT.json` | Selected sequences (metadata only) |
| `RHAN-ATLAS/14_VALIDATION/G5_CUSTODY_IDENTITY.json` | Owner vs. independent custodian (currently `UNASSIGNED`) |
| `RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_RESERVATION_DRAFT.json` | Blocked draft — **not** a reservation |
| `RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_RESERVATION.json` | Executed H-1 reservation (does not exist yet) |
| `RHAN-ATLAS/14_VALIDATION/G5_NEAR_DUPLICATE_AUDIT.json` | H-2 audit (does not exist yet) |
| `RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_SEALED.json` | H-3 seal (does not exist yet) |
| `RHAN-ATLAS/14_VALIDATION/G5_H4_CUSTODY_RECEIPT.json` | H-4 mandatory custody receipt (does not exist yet) |
| `RHAN-ATLAS/14_VALIDATION/G5_H0_FREEZE_CANDIDATE.md` | Signed H-0 commitment |
| `RHAN-ATLAS/14_VALIDATION/G5_H0_FREEZE_CANDIDATE.json` | Machine-readable H-0 record |
| `holdout.tar.gz.gpg` (custodian machine) | GPG AES-256 archive of the surviving candidate bytes **(does not exist yet — created at H-4)** |
