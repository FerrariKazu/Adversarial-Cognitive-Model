# G5 Blockers (owner decision: holdout sealed, 2026-12-06)

**Status:** OWNER DECISION RECORDED · HOLDOUT SEALED · H-7 NOT FROZEN · H-8 NOT ISSUED · NO GIT COMMIT
**Date:** 2026-12-06
**Owner:** Youssef Mekky (signature "Mekky provided")
**Canonical machine record:** `G5_H7_FREEZE_CANDIDATE.json` (blocked_by + status_note updated).

## Owner decision (2026-12-06)

Holdout kept SEALED. Reason: reserving the one-shot gate for an improved candidate. Development result labelled EXPLORATORY (not a confirmatory negative): Δ2 0.144–0.148, LCB ≈ 0.099, n = 99/119, not shown at +0.10 on development data; five-checkpoint sweep disclosed. No holdout access, no freeze, no H-8, no retraining, no commits.

## Blockers to H-7 freeze / H-8 issuance (all must clear, or be explicitly waived by owner)

1. **Reconsideration condition (A) or (B) not met.** Need either (A) a candidate with dev point Δ2 ≥ 0.15 AND LCB95(Δ2) ≥ +0.10 (under registered prototype + frozen calibration T=0.4385987576976335 + registered bootstrap conventions), or (B) an explicit owner decision that trained.pt is final. Currently neither holds (best: trained.pt 0.1480/0.0989).
2. **Independent recomputation sign-off pending** (mechanical dry run done; sign-off outstanding) — Owner.
3. **OSF Update not yet submitted** (manual web action via osf.io/exfwh Update button) — Owner. Draft: `G5_OSF_UPDATE_DRAFT_SINGLE.md` (includes hold decision + reconsideration conditions).
4. **Formal owner-signed record** (signature "Mekky provided") — Owner.
5. **Sealed holdout not opened** (H-8 not triggered) — Custodian (Mekky). Holdout stays sealed until (1) clears.
6. **Data/supervision gaps** for any improved candidate: box/mask/color/visibility supervision; manifest reconciliation (767 vs 1,145); calibration validity. See `G5_DATA_NEEDS_REPORT.md`.

## Reconsideration conditions (verbatim)

- (A) A candidate demonstrates dev point Δ2 ≥ 0.15 AND LCB95(Δ2) ≥ +0.10 on development data.
- (B) An explicit owner decision that trained.pt is final (no further candidate expected), recorded with reason and date.

Until (A) or (B) holds: holdout stays sealed; H-7 stays unfrozen; H-8 stays unissued; development result stands as exploratory.

## What is NOT blocked (mechanical work that can proceed without holdout)

- OSF Update submission (manual web action) using `G5_OSF_UPDATE_DRAFT_SINGLE.md` (owner will do later).
- Independent recomputation sign-off.
- Supervision/data work per `G5_DATA_NEEDS_REPORT.md` (no training, no holdout), including manifest reconciliation (767 vs 1,145), box/mask acquisition, color/visibility scope decision.
- Building a clean evaluation set (≥15 annotated sequences per category; inventory supplies only 40) per `G5_MODEL_IMPROVEMENT_PLAN.md` step 4.
- Refitting calibration T for any new candidate (do not carry 0.44 over).
- Correction of stale power figures (23% / MDE 0.1566) in reports (done, 2026-12-06).

## New planning artifacts (2026-12-06)

- `G5_MODEL_IMPROVEMENT_PLAN.md` — one-page plan ordered by effort, with authorization markers.
- `G5_DATA_NEEDS_REPORT.md` — updated: manifest discrepancy expanded (§2), calibration T refit (§1.1), roadmap corrected (§6) with duplicate training step removed and clean-evaluation-set step added.
- `G5_DATA_NEEDS_REPORT.md` §6 supply estimate: 40 annotated unexposed sequences available (4/category); 110 more needed (storage + annotation effort; license out of scope per owner).