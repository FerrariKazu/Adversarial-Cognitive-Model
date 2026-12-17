# H-6 Evaluator Freeze — Owner Signature

**Status:** `H6_FROZEN` · **frozen = true (evaluator source group only)** ·
**NO HOLDOUT OPENED · NO PREREGISTRATION · NO MODEL TRAINING**
**Date:** 2026-12-04T23:58:49Z
**Machine artifact:** `14_VALIDATION/G5_EVALUATOR_FREEZE_CANDIDATE.json`
**Manifest root:** `0657f33b4577294db8aa9be0a5b084f5b6c0f9f39e46501f4b317ed019406689`
**Source root:** `d9512fca58189870538f808ac4725d2196860c1e38b4512351e7a07a6c5aa0c3`
**Custodian at signing:** Youssef Mekky

This is the owner-signed record that freezes the G5 evaluator source group (H-6). It
binds the evaluator implementation, schema/contracts, conformance tests, build
configuration and dependency lock. It does not require or create any confirmatory
frame manifest, model artifact, or holdout access.

## What is frozen

- Evaluator sources (15 files), conformance tests (12 files), build config (1 file),
  dependency lock (1 file): 29 entries total.
- Manifest root sha256: `0657f33b4577294db8aa9be0a5b084f5b6c0f9f39e46501f4b317ed019406689`
- Source root sha256: `d9512fca58189870538f808ac4725d2196860c1e38b4512351e7a07a6c5aa0c3`
- Integrated G5 audit: 401 tests passed; manifest `sha256sum -c` exit 0 (all OK).

## What is NOT frozen by this artifact

- The confirmatory frame manifest (absent by design; defined only by the sealed holdout).
- Model checkpoints, calibration, comparator weights.
- Sample size n, MDE, statistical preregistration (H-7).
- The holdout itself remains sealed and unopened.

## Signature block

| Field | Value |
|---|---|
| Approver | FerrariKazu |
| Role | Owner |
| UTC date | 2026-12-04T23:58:49Z |
| Decision | ☑ Freeze H-6 evaluator source group  ☐ Reject  ☐ Amend |
| Signature reference | `OWNER-SIGN-OFF-EVALUATOR-FREEZE-2026-12-04` |
| Custodian at signing | Youssef Mekky |

**Signed 2026-12-04T23:58:49Z.** This freezes the evaluator source group only. H-7
(statistical preregistration + public timestamp) and H-8 (single authorised opening)
remain pending and are not advanced by this signature.

## What this document did not do

No holdout opened; no model trained or calibrated; no sample size fabricated; no
preregistration frozen; no Git commit. G5 remains NOT RUN; G4 remains FAIL.
