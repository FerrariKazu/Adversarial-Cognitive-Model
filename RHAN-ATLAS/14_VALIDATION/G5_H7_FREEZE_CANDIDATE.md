# G5 H-7 Freeze Candidate — For Owner Signature

**Status:** `NOT_FROZEN` · **frozen = false** · **NO H-7 FREEZE · NO H-8**
**Date prepared:** 2026-12-05
**Machine artifact:** `14_VALIDATION/G5_H7_FREEZE_CANDIDATE.json`
**Record canonical sha256:** `51ec3b3e7fad791be0c94d62fe995897e787abf7ff2225a42fe60ea7553b2a1f`

This is the mechanical-completion record for H-7. It is **not** a freeze. The H-7 freeze is an owner action (one-way) and has not been performed. All in-repo mechanical prerequisites are complete; formal owner sign-off, independent recomputation sign-off, and the confirmatory frame manifest (sealed holdout) remain pending.

## Mechanical completion (verified)

| Item | Value / Status |
|---|---|
| evaluator_manifest_sha256 | `638458ca8462d04111b9316a02172923f2d5271247f3a9238806b1a094a5dc8c` (verified, 29/29) |
| test_suite_sha256 | `608737cedba2a6233f31a0cdc360bf1ed2b328f362c656430dba89ec17ef9165` |
| dependency_lock_sha256 | `8f4d1ee835505a2328ec3bd8760711bc0ecd42585c756b9ac9e30eebfb57ce9c` |
| comparator_code_hash | `594efbd266f4d6e4877de9cd69f67d797d17efba79ebd015a8343beaa4c2a0ec` |
| calibration_artifact_hash (interp B) | `7ff1132c1ccefd1eb792f581c75cbc6529ca2e573ea4230fac9732aa794506ac` |
| conventions_approved | true (PRNG pcg64, draw order per_category_sequential_integers, quantile linear) |
| resample_count / seed | 10000 / 20261205 |
| bootstrap amendment (H-6) | signed 2026-12-05 (`G5_H6_AMENDMENT_01.json`) |
| dry run | completed (`G5_DRY_RUN_REPORT.md`) |
| allocation procedure | written (`G5_ALLOCATION_PROCEDURE.md`) |
| crash policy | written (`G5_DEV_PILOT_EXPANSION_DECISION_RULE.md`) |
| decision rule | written (`G5_DEV_PILOT_EXPANSION_DECISION_RULE.md`) |
| conformance tests | 22 passed |
| calibration guard tests | 3 passed |
| bootstrap tests | 23 passed |

## Pending (owner / holdout gated)

1. Formal owner-signed record for conventions approval (agent transcription replaced; formal signature pending).
2. Independent recomputation sign-off (mechanical dry run done; sign-off pending).
3. `frame_manifest_sha256` — confirmatory frame population defined by sealed holdout; remains null until H-8.
4. Sample size resolved to 316 (owner decision 2026-12-06); MDE/power documented in prereg draft. (Previously unresolved.)
5. H-7 freeze (owner action, one-way).
6. H-8 trigger phrase issuance (owner action) — **PENDING, NOT ISSUED. Holdout NOT opened.**

## Endpoint hierarchy (Option B)

Δ1 and Δ2 are **co-primary**: the registered success criterion requires LCB95(Δ1) > +0.10 **and** LCB95(Δ2) > +0.10. ECE/Brier are secondary. Neither co-primary endpoint is demoted to exploratory after observing results.

## H-8 trigger status

- **Status: not_issued.** The H-8 trigger phrase (HOLDOUT-OPEN-AUTHORISED) has NOT been issued and the holdout has NOT been opened.
- H-7 freeze (NOT_FROZEN) must precede H-8 issuance and execution.
- Earlier 'already issued' wording was unverified and is corrected here.

## OSF update (pending, before holdout opening)

Update the OSF registration (osf.io/exfwh) via the Update button with: sample size 316; MDE + power statement; expansion results (100 seq / 790 frames) disclosed as pilot evidence collected after first registration; frame_manifest_sha256 (when available); decision record; co-primary endpoint wording.

## Signature block (pending)

| Field | Value |
|---|---|
| Approver | (pending) |
| Role | Owner |
| UTC date | (pending) |
| Decision | ☐ Freeze H-7  ☐ Reject  ☐ Amend |
| Signature reference | (pending) |

**This document does not freeze H-7.** H-7 freeze and H-8 trigger remain owner actions. No holdout opened; no Git commit. G5 remains NOT RUN.