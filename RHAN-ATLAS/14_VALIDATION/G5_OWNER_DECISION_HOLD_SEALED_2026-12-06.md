# G5 Owner Decision — Holdout Sealed (2026-12-06)

**Status:** OWNER DECISION RECORDED · HOLDOUT SEALED · H-7 NOT FROZEN · H-8 NOT ISSUED
**Date:** 2026-12-06
**Owner:** Youssef Mekky (signature "Mekky provided")
**Decision:** Keep the confirmatory holdout SEALED. Do not freeze H-7. Do not issue H-8. Do not run the confirmatory pipeline. Label the development result EXPLORATORY, not a confirmatory negative.

## Reason

Reserving the one-shot gate for an improved candidate. The development result (Δ2 0.144–0.148, LCB ≈ 0.099, n = 99/119, not shown at +0.10 on development data; five-checkpoint sweep disclosed) does not clear the reconsideration bar, and the holdout is underpowered for the observed effect (SE ≈ 0.019 at holdout composition; power ~67% at Δ2=0.14, ~80% at 0.148). Spending it now would burn the only real-data acceptance gate for a likely inconclusive result.

## Conditions for reconsidering (spending the holdout)

- (A) A candidate demonstrates dev point Δ2 ≥ 0.15 AND LCB95(Δ2) ≥ +0.10 under the registered DINOv2 prototype, frozen calibration T=0.4385987576976335, and registered bootstrap conventions; OR
- (B) An explicit owner decision that trained.pt is final (no further candidate expected), recorded with reason and date.

## Development result (exploratory, labelled as such)

- trained.pt (99 seqs): Δ2 point 0.1480, LCB95 0.0989.
- Pooled (20 pilot + 99 expansion = 119 seqs): Δ2 0.14435, LCB95 0.09874, replicate SE 0.02812.
- Five-checkpoint sweep (99 seqs): trained.pt 0.1480/0.0989; r3.pt 0.1360/0.0835; r3b.pt 0.0979/0.0464; r3c.pt 0.0996/0.0550; r2.pt 0.0327/−0.0037.
- Not shown at +0.10 on development data. Not a confirmatory negative.

## Hard boundaries maintained

No holdout access. No H-7 freeze. No H-8. No retraining. No threshold/margin/comparator/bootstrap changes. No commits. Development result labelled exploratory, not confirmatory.

## Pointers

- OSF Update draft (hold decision + reconsideration conditions): `G5_OSF_UPDATE_DRAFT_SINGLE.md`.
- Data needs (no training): `G5_DATA_NEEDS_REPORT.md`.
- Blockers: `G5_BLOCKERS.md` + `G5_H7_FREEZE_CANDIDATE.json`.