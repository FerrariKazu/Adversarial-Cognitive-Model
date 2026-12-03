# G5 Holdout Access Log

**Project:** RHAN-ATLAS  
**Evaluation gate:** G5 (confirmatory CO3D evaluation)  
**Purpose:** Tamper-evident record of every access event touching the reserved holdout sequences or their encrypted archive.  
**Custodian model:** Independent human custodian, distinct from owner `FerrariKazu`, holds the archive passphrase. **The custodian is UNASSIGNED** (`G5_CUSTODY_IDENTITY.json`: `custodian: null`, `UNASSIGNED`), so H-1 is blocked and H-2/H-3 refuse. The owner may not act as custodian, and an "agent-supervised vault" is not a person: both are refused in code (`require_independent_custodian`). Encryption is GPG symmetric AES-256 (`holdout.tar.gz.gpg`); no `age` recipient is used.

---

> [!IMPORTANT]
> This log is append-only. Never delete or modify existing entries.  
> Every opening of the encrypted archive — whether full or partial — must be recorded **before** any result is computed.  
> H-8 (the single authorised opening) requires the trigger phrase documented in `.agent/rules/holdout_deny.md`.

---

## Column Definitions

| Column | Description |
|---|---|
| `timestamp_utc` | ISO 8601 UTC timestamp of the event |
| `actor` | Who performed the action (owner, agent, external reviewer) |
| `step` | Protocol step label (H-0 through H-8) |
| `action` | What was done |
| `justification` | Why it was done |
| `outcome` | Result / status |

---

## Access Record

| timestamp_utc | actor | step | action | justification | outcome |
|---|---|---|---|---|---|
| 2026-11-29T01:55:00Z | FerrariKazu (Owner) | H-0 | Sign-off on freeze candidate | Commits selection of holdout sequences from pool; no data downloaded or opened | `H0_OWNER_SIGNED_SELECTION_COMMITTED` |
| 2026-11-29T04:01:00Z | Antigravity Agent (supervisor) | H-0 | Created deny-list rule, access log, and custody workflow document | Implements custody controls as directed by owner | `CUSTODY_CONTROLS_INSTALLED` |
| 2026-11-29T04:13:00Z | FerrariKazu (Owner) | H-1 / H-2a | Granted R-04 (`confirmatory_holdout`) in `G5_AUTHORIZATION_REGISTRY.json`; froze H-2a near-duplicate thresholds in `G5_NEAR_DUPLICATE_AUDIT_SPEC.md` | Unblocks H-1 reservation and H-2 near-duplicate audit | `R04_GRANTED_H2A_FROZEN` |
| 2026-11-29T04:14:00Z | Antigravity Agent (supervisor) | H-1 | Built `G5_HOLDOUT_RESERVATION_DRAFT.json` via `scripts/build_reservation_draft.py` (316 sequences, custodian `FerrariKazu (agent-supervised-vault)`, `reservation_sha256: d2a0db34a57d0b9464938c512467747a29cb31a1571640c9a285d6f8c3a3f122`) | Completes H-1 reservation draft; awaiting H-2 near-duplicate audit and H-3 seal | `H1_RESERVATION_DRAFT_BUILT` |
| 2026-11-29T07:10:00Z | Antigravity Agent (supervisor) | H-1 (correction of the 04:14Z entry) | Superseded the custodian recorded at 04:14Z. `FerrariKazu (agent-supervised-vault)` is refused by `require_independent_custodian`: the owner may not be custodian, and an agent-supervised vault label is not a person. Custody is externalised to `RHAN-ATLAS/14_VALIDATION/G5_CUSTODY_IDENTITY.json` (`owner: FerrariKazu`, `custodian: null`, `UNASSIGNED`). The 316-sequence selection is preserved as a **blocked draft** (`G5_HOLDOUT_RESERVATION_DRAFT.json`, `reserved: false`, `reservation_sha256: ae4aed1e7aa02ceeb41050a75e2c393c2ecfcd9358adb91451226cd77b18c632`); the earlier hash `d2a0db34…` is void. | H-4 custody requires a passphrase holder who is not the beneficiary | `H1_CUSTODY_MODEL_CORRECTED_RESERVATION_BLOCKED` |

---

## Upcoming Required Entries

The following entries MUST be added before the corresponding step executes:

| Step | Trigger | Required Entry |
|---|---|---|
| H-1 | Owner grants `confirmatory_holdout` / R-04 | Reservation draft approved |
| H-2 | Near-duplicate audit runs | Audit parameters frozen, audit initiated |
| H-3 | Near-duplicates removed from pool | Cleaned pool sealed |
| H-4 | Holdout sequences downloaded and sealed | Encryption passphrase applied, archive hash recorded |
| H-7 | Statistical preregistration frozen | OSF URL + public timestamp recorded here |
| H-8 | Single authorised opening | Trigger phrase issued, preregistration URL confirmed, outcome recorded |

---

## H-4 Sealed Hash (to be filled at sealing time by the custodian)

```
sha256(<holdout.tar.gz.gpg>)  = PENDING
archive_size_bytes           = PENDING
encryption                   = gpg symmetric, AES-256 (cipher 9), passphrase custodian-only
h0_commitment_sha256         = fab2fa6bd5c1489f1bb948b8d192c4d02ea2e5171ae743fe9d5dcf85da1c7aad
h1_reservation_sha256        = PENDING   # executed reservation, not the blocked draft
h2_audit_root_sha256         = PENDING
h3_seal_sha256               = PENDING
h2_clean_inventory_sha256    = PENDING   # surviving-image manifest, hash-verified after recovery
recovery_verified            = PENDING   # every recovered byte re-hashed
receipt_sha256               = PENDING   # G5_H4_CUSTODY_RECEIPT.json
```

> [!NOTE]
> Plaintext retirement is custodian-attested; **no guaranteed-erasure claim is made**. `rm -rf` is deletion, not proof of destruction on an SSD.

---

## H-7 Public Timestamp (to be filled before H-8)

```
osf_url              = PENDING
git_tag              = PENDING
preregistration_hash = PENDING
timestamped_at_utc   = PENDING
```
