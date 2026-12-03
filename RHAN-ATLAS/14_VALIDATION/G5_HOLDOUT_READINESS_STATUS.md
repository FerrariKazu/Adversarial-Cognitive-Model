# G5 Holdout Readiness — H-0 … H-4 Prepared, Custodian Still Required

**Status:** TOOLING READY · **H-0 PENDING OWNER SIGNATURE** · **H-1…H-4 NOT EXECUTED** ·
**NO CUSTODIAN** · **NOTHING RESERVED · NOT AUDITED · NOT SEALED · NOT OPENED**
**Date:** 2026-11-29
**G5 NOT RUN · G4 FAIL (unchanged) · U-01 OPEN · Wave 4 BLOCKED**

This document records the exact execution state of the holdout chain after the D-14 approval. It is
a readiness statement, not a reservation and not a seal.

---

## 1. H-0 — freeze candidate prepared, unsigned

`G5_H0_FREEZE_CANDIDATE.json` (root `fab2fa6b…1c7aad`) and
`G5_H0_FREEZE_CANDIDATE.md` are the sign-off artifact. The candidate fixes the approved floors
(≥ 3 primary, ≥ 6 sensitivity), the ten categories, the many-view reserve, and a deterministic
category-stratified ranking with a pre-committed salt/seed and a full ranking digest. It refuses
`frozen: true` until the owner signs. **H-0 is not frozen.**

## 2. H-1 — reservation tooling ready, preconditions absent

`rhan_atlas/data/holdout_readiness.py::build_reservation_draft` is fail-closed on:

1. a **named custodian** — **ABSENT**;
2. a **frozen holdout-selection commitment SHA-256** — the H-0 artifact is unsigned, so no such
   hash is frozen (the candidate root is not a freeze);
3. a granted `confirmatory_holdout` authorization record for the subject — **ABSENT** (registry
   reports zero granted records; R-04's institutional aspect is covered by the professor
   permission, but the operational record is still not transcribed).

It computes the selection with `select_evaluation_subset_random`, verifies each category can supply
its n, records `selection_sha256`, and returns `reserved: false`, `sealed: false`,
`labels_opened: false`. It never reads an image, mask or label.

**H-1 cannot execute until items 1–3 exist.**

## 3. H-2 — hash-only audit tooling ready, not run

`audit_phash_sequences` consumes **precomputed pHashes only**. It returns one verdict per candidate
sequence: `excluded_confirmed` (Hamming ≤ 4), `review_required_stage_c` (5–8, never an automatic
exclusion), or `clear` (≥ 9). Blocking is a recall device; the exact distance always decides. The
real audit has not run and cannot run without a reservation; no holdout hash was computed here.

## 4. H-3 — sealing tooling ready, not executed

`seal_holdout` requires rows, a clean exposure ledger, a `confirmatory_holdout` grant, a custodian
and a frozen **selection commitment**. It refuses duplicate frames, any historically exposed
sequence, an empty holdout, and a missing commitment. A successful seal has `opened: false`, an
empty access log, and binds `selection_commitment_sha256`; `final_preregistration_sha256` is `null`
at seal time because H-7 has not happened.

## 5. H-4 — custody receipt ready, not issued

`build_custody_receipt` binds the seal hash, the selection commitment, frame/sequence counts,
category counts and the audit hash. With `require_clear=True` (default) it refuses if any review-band
or excluded sequence remains. It returns `frozen: false`; the owner freezes it, not the function.

---

## 6. Dependency reconciliation — two different artifacts, explicitly separated

The apparent conflict was: **H-1 needed a frozen preregistration hash, but H-7 (final
preregistration) comes after training and the pilot.** They are different artifacts.

| Artifact | When | Contents | Gates |
|---|---|---|---|
| **A. Holdout-selection commitment** (H-0 freeze) | **before training** | pool root, selection rule, salt, seed, full ranking, floors, category set, many-view reserve | H-1 reservation, H-3 sealing |
| **B. Final confirmatory statistical preregistration** (H-7) | **after training and pilot, before opening** | estimand, margin, n (or MDE), model/checkpoint hashes, evaluator hash, sealed frame-manifest hash, exclusion rules, deviations policy | H-8 opening |

Why A must precede training: if the holdout were selected after development outcomes, those outcomes
could influence selection. Why B cannot precede training: n depends on the development pilot's
paired σ and effect estimate, and the model hashes do not exist until the candidate and comparator
are trained and frozen.

### 6.1 What changed in code (2026-11-29)

- `seal_holdout(..., selection_commitment_sha256=...)` now binds **artifact A**, records
  `commitment_kind = "holdout_selection_commitment"`, and leaves
  `final_preregistration_sha256 = None`. `preregistration_sha256` is retained only as a legacy
  alias for the selection commitment.
- `record_final_preregistration(sealed, final_preregistration_sha256=...)` records **artifact B** at
  H-7. It is single-assignment: a different value later is refused; it recomputes the seal; it
  refuses an already-consumed holdout.
- `open_holdout` now **requires B**: a sealed manifest whose
  `final_preregistration_sha256` is still `None` cannot be opened, and the supplied hash must equal
  it. The access entry records both A and B.
- `build_reservation_draft` binds **A**, and its payload records
  `final_preregistration_sha256: null`.
- `build_custody_receipt` reports both, with B null until H-7.

This removes the circular dependency without weakening the gate: the holdout cannot be selected
after outcomes (A is pre-training), and it cannot be opened without the final statistical plan
(B is checked at H-8).

## 7. Exact execution order once preconditions exist

| Step | Requires | Command / function |
|---|---|---|
| H-0 sign | owner | complete the signature block in `G5_H0_FREEZE_CANDIDATE.md`; record the frozen hash |
| H-1 | custodian, H-0 hash, grant | `build_reservation_draft(pool, n_per_category=..., seed=20261129, custodian=..., registry=..., subject=..., selection_commitment_sha256=<H-0 root>)` |
| H-2 | H-1 | `audit_phash_sequences(candidate_hashes, reference_hashes)`; stage C for review band |
| H-3 | H-2 clear-or-excluded result, custodian | `seal_holdout(rows=..., ledger=..., registry=..., subject=..., custodian=..., selection_commitment_sha256=<H-0 root>)` |
| H-4 | H-3, audit | `build_custody_receipt(sealed, audit=..., require_clear=True)` |
| H-7 | training + pilot | `record_final_preregistration(sealed, final_preregistration_sha256=<H-7 hash>)` |
| H-8 | H-7, custodian | `open_holdout(sealed, registry=..., token=..., final_preregistration_sha256=<H-7 hash>, opened_by=...)` |

**No step above has been executed.** H-2 is not run on the real holdout; no label, mask or image of a
confirmatory sequence has been read.

## 8. Blockers, stated plainly

1. **No named custodian** — the hard blocker for H-1 through H-4.
2. **H-0 is unsigned** — no frozen selection commitment exists.
3. **No transcribed `confirmatory_holdout` authorization record** — the owner-level acceptance and
   the professor permission cover the institutional question, but the registry record is still
   required by the fail-closed tooling.
4. **No frozen H-2a thresholds** — the audit can run hash-only but a threshold freeze record is still
   needed before verdicts are acted on.

## 9. What this document does not claim

The holdout is not reserved, audited, sealed, eligible or opened. Capacity numbers are metadata
capacity, not verified eligibility. H-0 is not frozen. G5 remains **NOT RUN**.

## Provenance

- `rhan_atlas/data/holdout.py` (`seal_holdout`, `record_final_preregistration`, `open_holdout`).
- `rhan_atlas/data/holdout_readiness.py` (`build_reservation_draft`, `audit_phash_sequences`,
  `build_custody_receipt`).
- `rhan_atlas/data/holdout_h0.py`; `scripts/build_g5_h0_freeze_candidate.py`.
- `tests/test_rhan_atlas_holdout.py`, `tests/test_rhan_atlas_holdout_readiness.py`,
  `tests/test_rhan_atlas_g5_holdout_h0.py`.
- No commit.
