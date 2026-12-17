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

---

## Corrections and Reconciliation (appended 2026-12-05, non-destructive)

**Provenance note:** Historical entries above are preserved verbatim. This section is an
appended correction record; no prior row was deleted or modified. Authoritative sources
for the facts below: `G5_CUSTODY_IDENTITY.json`, `G5_HOLDOUT_RESERVATION.json`,
`G5_NEAR_DUPLICATE_AUDIT_AMENDMENT_01.json`, `G5_HOLDOUT_SEALED.json`,
`G5_H4_CUSTODY_RECEIPT.json`. The header statement that "the custodian is UNASSIGNED"
is superseded by this correction and retained only as historical context.

### Custodian assignment (supersedes earlier unassigned/refused entries)

| Field | Value | Source |
|---|---|---|
| Custodian | Youssef Mekky | `G5_CUSTODY_IDENTITY.json` (`custodian`, `custodian_status: ASSIGNED`) |
| Role | `independent_local_custodian` | `G5_CUSTODY_IDENTITY.json` |
| Assigned at (UTC) | 2026-11-29T19:27:40.329792+00:00 | `G5_CUSTODY_IDENTITY.json` (`assignment.assigned_at_utc`) |
| Assigned by | owner FerrariKazu on custodian acceptance (signature `MEKKY`, 2026-11-29 09:05 local) | `G5_CUSTODY_IDENTITY.json` |
| Independent of owner | true | `G5_CUSTODY_IDENTITY.json` |
| Passphrase holder | custodian only, off this machine | `G5_CUSTODY_IDENTITY.json` |

Earlier entries recording `FerrariKazu (agent-supervised-vault)` (refused by
`require_independent_custodian`) and `custodian: null / UNASSIGNED` remain as the
historical record of the blocked state; this correction supersedes their custody
status. `G5_HOLDOUT_RESERVATION_DRAFT.json` (`custodian: null`, `reserved: false`,
`blocking_conditions: ["custodian_unassigned"]`) is likewise historical and is
superseded by the executed reservation below.

### Completed H-0 through H-4 activities

| Step | Status | Key artifacts / hashes |
|---|---|---|
| H-0 | Complete | Owner sign-off 2026-11-29T01:55:00Z; selection commitment sha256 `fab2fa6bd5c1489f1bb948b8d192c4d02ea2e5171ae743fe9d5dcf85da1c7aad` |
| H-1 | Complete (executed) | Reservation by Youssef Mekky, 2026-11-29T19:28:54Z; 316 sequences; `reservation_sha256` `65d356616f0cdb3f3fa27d02692850b189b668e1d6f1b9c0507c67fdbc302266`; `G5_HOLDOUT_RESERVATION.json` status `RESERVED`; `reserved: true`. Draft (`G5_HOLDOUT_RESERVATION_DRAFT.json`) remains blocked/historical. |
| H-2 | Complete | Near-duplicate audit amendment: 0 unresolved pairs, 1,836 clean frames; audit root sha256 `c017785fcc13d40d69441ac1ace953917ae909b9ce6e71e9cba695a8d20efee4`; clean inventory sha256 `2cd9df7a08df4e04fe1a69a1efbfd6886cace631c7118b1c5cdddb59db602efe` |
| H-3 | Complete (sealed, unopened) | `G5_HOLDOUT_SEALED.json`: 1,836 frames; `opened: false`; `h3_seal_sha256` `209b95dc8f5745890a52b73c53c5fcc3a3a7ac3d63fabcd9805b615213e6b8fb`; `h3_rows_sha256` `4d02a0959721f224348c8744f9c71357161f0012621a9dc41576d0ba1dca02ee`; exposure ledger sha256 `043c72fadaf1fa599744472772cc990b8ecc61bad81d8982e85bf79e6d3e7fad`; holdout pool overlap with the 1,019 exposed sequences: 0 |
| H-4 | Complete | Custody receipt recorded 2026-12-01T08:19:23Z by custodian; archive sha256 `2a2a61a24e45d8ac4c9d84fb52a757d9e2ff081ddf4ade9bbeec244efc9c9477`; size 131,505,850 bytes; `receipt_sha256` `494bb97f422ea064bd5709356f371a57271d1d13bc224f45037cf374a6e93c0a`; recovery verified 1,836/1,836 files, 0 hash mismatches, 0 missing, 0 unexpected |

### H-4 sealed hash (filled from custodian receipt; previously PENDING)

```
sha256(<holdout.tar.gz.gpg>)  = 2a2a61a24e45d8ac4c9d84fb52a757d9e2ff081ddf4ade9bbeec244efc9c9477
archive_size_bytes           = 131505850
encryption                   = gpg symmetric, AES-256 (cipher 9), passphrase custodian-only
h0_commitment_sha256         = fab2fa6bd5c1489f1bb948b8d192c4d02ea2e5171ae743fe9d5dcf85da1c7aad
h1_reservation_sha256        = 65d356616f0cdb3f3fa27d02692850b189b668e1d6f1b9c0507c67fdbc302266
h2_audit_root_sha256         = c017785fcc13d40d69441ac1ace953917ae909b9ce6e71e9cba695a8d20efee4
h3_seal_sha256               = 209b95dc8f5745890a52b73c53c5fcc3a3a7ac3d63fabcd9805b615213e6b8fb
h2_clean_inventory_sha256    = 2cd9df7a08df4e04fe1a69a1efbfd6886cace631c7118b1c5cdddb59db602efe
recovery_verified            = true (1836/1836 files, 0 mismatches)
receipt_sha256               = 494bb97f422ea064bd5709356f371a57271d1d13bc224f45037cf374a6e93c0a
```

### H-7 / H-8 status (unchanged by this correction)

- H-7: NOT FROZEN. `final_preregistration_sha256` is null on the seal. Sample size unresolved
  (`sample_size: null`, `sample_size_status: unresolved`); no pilot sd available; model/comparator
  hashes not frozen; no public timestamp. The H-7 Public Timestamp block above remains PENDING.
- H-8: NOT OPENED. `opened: false`. No H-8 entry may be added until H-7 is frozen and
  timestamped and the owner issues the trigger phrase
  `HOLDOUT-OPEN-AUTHORISED — preregistration: <OSF-URL> — timestamp: <ISO8601>`.
- Holdout remains sealed and unopened; no labels opened; no holdout data read by this correction.

### Remaining blockers after this correction

1. H-6 evaluator freeze requires owner signature (candidate status `UNFROZEN_PENDING_OWNER`).
   The "A real custodian is not appointed" blocking condition is now resolved by this
   correction; the owner-signature condition remains.
2. H-7 requires authorized pilot analysis on permitted development sequences (D-10, R-02/R-04),
   mask supervision (B-02/B-03/B-04), trained candidate/comparator artifacts, and resolution of
   the R4h1b population-exposure problem (0/100 banana sequences currently eligible).
3. H-8 requires (1) and (2) plus the owner trigger phrase.
4. Cumulative gate rule: G4 FAIL blocks any G5 PASS claim even if G5 runs and passes.

---

## Local Verification Entry — 2026-12-06 (custodian-authorized hash check)

**Actor:** FerrariKazu (Owner), on authorization of custodian Youssef Mekky.
**Step:** H-3 seal-integrity verification only (no opening).
**Action:** Ran `verify_sealed_holdout` on `RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_SEALED.json`. Metadata-only: no frames, masks, or labels were loaded or viewed.

**Command:**

```bash
cd "/home/ferrarikazu/Adversarial Cognitive Model" && python3 -c "
import json
from rhan_atlas.data.holdout import verify_sealed_holdout, sha256_bytes
from rhan_atlas.serialization.canonical import canonical_json_bytes
p='RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_SEALED.json'
d=json.load(open(p))
rows_sorted = sorted(d['rows'], key=lambda r:(r['sequence_id'], r['frame_id']))
print('status', d.get('status'))
print('opened', d.get('opened'))
print('seqs', d.get('sequence_count'))
print('frames', d.get('frame_count'))
print('rows_sha256', d.get('rows_sha256'))
print('recomputed rows_sha256', sha256_bytes(canonical_json_bytes(rows_sorted)))
recomputed_seal = verify_sealed_holdout(d)
print('verify_sealed_holdout returned', recomputed_seal)
print('seal matches', recomputed_seal==d['seal_sha256'])
"
```

**Output:**

```
status sealed
opened False
seqs 289
frames 1836
rows_sha256 4d02a0959721f224348c8744f9c71357161f0012621a9dc41576d0ba1dca02ee
recomputed rows_sha256 4d02a0959721f224348c8744f9c71357161f0012621a9dc41576d0ba1dca02ee
verify_sealed_holdout returned 209b95dc8f5745890a52b73c53c5fcc3a3a7ac3d63fabcd9805b615213e6b8fb
seal matches True
```

**Outcome:** PASS. `rows_sha256` = `4d02a0959721f224348c8744f9c71357161f0012621a9dc41576d0ba1dca02ee` (289 sequences, 1,836 frames); seal recomputed and matches; `opened` remains false. Holdout not opened.
