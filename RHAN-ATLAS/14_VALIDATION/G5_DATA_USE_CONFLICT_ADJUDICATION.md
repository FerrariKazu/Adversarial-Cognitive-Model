# G5 Data-Use Authorization Conflict — Adjudication

**Status:** **UNRESOLVED — FAIL-CLOSED** · **G5 NOT RUN** · **U-01 OPEN** · **G4 FAIL (unchanged)** ·
**Wave 4 BLOCKED** · **ADR-016 PROPOSED** · **NOTHING FROZEN**
**Date:** 2026-11-27
**Question:** the M1 verbal approval is recorded as CONFIRMED in one place and PENDING in another.
Which record governs, and does the verbal approval permit G5 data use?

**Answer:** the authoritative data-use register governs, and it says not granted. The verbal record
is retained as attestation, not as authorization. Nothing that requires `data_use` may proceed
until a written, attributed record exists. R-01 and R-02 remain requests.

---

## 1. The two records

| Record | Content | Authority claimed |
|---|---|---|
| `research/stage1d_preregistration_closure_v1/data_use_approval_register.csv` | CO3D v2 → `pending` | programme status table for data-use approvals |
| `research/stage1d_m1_final_closure_v2/verbal_approval_record.md` | institutional/professorial verbal approval, `CONFIRMED BY USER`, 2026-11-24, for non-commercial academic research on CO3D v2 "as previously described" | contemporaneous record of a conversation |

The verbal record is explicit about its own limits: approver names and titles were not supplied, no
instrument is cited, and it is a record of an attestation rather than independent verification.

Two further records carry the conflict forward:

- `14_VALIDATION/G5_EXTERNAL_AUTHORIZATION_AUDIT.md` classifies `data_use` as
  **PARTIAL / CONFLICTED** and names the missing evidence: a written, attributed, dated record
  naming the approving authority, reconciled with the register, stating whether it covers a
  confirmatory evaluation.
- `14_VALIDATION/G5_AUTHORIZATION_REGISTRY.json` has an **empty** record list; every category reads
  `not_recorded`. Its own note says nothing in it grants or implies permission.

## 2. Why the register governs

1. **It is the only source that assigns status.** The verbal record asserts an event; the register
   is the instrument that turns events into a programme-level status. A status table is not
   overridden by a narrative note elsewhere; it is updated by a new entry, with attribution.
2. **The verbal record cannot satisfy the project's evidence standard.** The Stage 4 validator
   (`rhan_atlas/governance/authorization.py`) rejects `verbal` among the placeholder evidence values
   (`none`, `implied`, `assumed`, `verbal`, `tbd`, `unknown`) and requires approver, role, date and
   scope on every granted record. This rule was written by this programme, so it is a **policy
   choice awaiting owner ratification**, not an inherited law — but it is the rule the project's own
   tooling enforces, and switching it off to admit a favourable record is exactly the failure mode
   the rule exists to prevent.
3. **Scope does not reach G5 even on the permissive reading.** The verbal approval covers
   "non-commercial academic research on CO3D v2 as previously described". It does not name
   annotation/mask acquisition, head training, a calibration fit, or a confirmatory evaluation, and
   it supplies no storage location or byte budget. The audit tracks those as separate categories
   precisely because one never implies another.
4. **A verbal approval can become valid — by being written down.** Transcription with approver
   name, role, date, scope and instrument, entered in the register, converts it into a record. That
   is R-01's ask. Until then the conflict is not evidence of permission; it is evidence of an
   unrecorded conversation.

## 3. Fail-closed consequences (current state)

| Action | Status | Blocking record |
|---|---|---|
| Use the 1,019 exposed sequences as development data | **permitted as historical/exploratory only** | already happened; classification is DEVELOPMENT_EXPLORATORY |
| Acquire CO3D masks / annotations | **BLOCKED** | R-02 `annotation_acquisition` not granted |
| Train or fine-tune heads, fit calibration | **BLOCKED** | R-03 / D-10 not granted |
| Construct or seal a confirmatory holdout | **BLOCKED** | R-04 / D-14 not granted |
| Evaluate a confirmatory holdout | **BLOCKED** | R-04 + no sealed holdout + no frozen preregistration |
| Publish aggregate metrics | **BLOCKED** | R-01 question (3) unanswered |

No combination of the records in §1 authorizes any row marked BLOCKED. The M1 approval remains
valid for what it was used for — the Stage 1D exploratory milestone — and its scope does not stretch
forward into G5.

## 4. Resolution procedure (owner action, not an agent action)

1. The approver (or the owner, relaying the approver) states in writing: name, role, date, purpose,
   whether a **confirmatory evaluation on a sealed holdout** is included, whether aggregate metric
   publication is permitted, storage location, byte budget, retention period.
2. The statement is entered in `data_use_approval_register.csv` (status `granted`, with an evidence
   reference that identifies the written instrument) and as one `AuthorizationRecord` in the
   registry.
3. `rhan_atlas/governance/authorization.py` validates the record: category, approver, role,
   timezone-aware date, scope naming the purpose, non-placeholder evidence.
4. Only then may `data_use` be treated as granted. A grant for `development_manifest` still does
   **not** cover `confirmatory_holdout`; the scope string must say so.
5. If the approver declines or narrows the scope, the register records that, and the G5 path is
   redesigned around what is permitted. It is not redesigned around what is convenient.

## 5. What this document does not do

It does not decide whether the conversation happened, who the approver was, or what they meant. It
records that the programme's own authoritative table says `pending`, that the only record of the
conversation lacks attribution and instrument, and that G5 therefore stays blocked. That is the
conservative reading, and the conservative reading is the only one available without the approver.
