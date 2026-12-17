# G5 OSF Update — Single Draft Text (NOT SUBMITTED)

**Registration:** https://osf.io/exfwh/ (CC0, DOI osf.io/exfwh)
**Action:** Use OSF "Update" button to amend the registered plan. Do NOT submit via API (none available).
**Owner/custodian:** Youssef Mekky · signature "Mekky provided"
**Date prepared:** 2026-12-06
**Hold decision (owner decision, 2026-12-06):** holdout SEALED. H-7 NOT frozen. H-8 NOT issued. Development result labelled EXPLORATORY (not a confirmatory negative). Reason: reserving the one-shot gate for an improved candidate.
**Candidate checkpoint decision (2026-12-06):** `checkpoints/rhan_head_trained.pt` (content hash `1126ed94032f169cf14bb6e5d55b92ad8279fbcb7b038d48724d7aa091d90a80`; file sha256 `fb3620e20a174adeabf528746db5b3e0f70a180eed76cafdc0c1d1bc8eff27ab`), per the decision rule "default to what you registered unless registering trained.pt is shown to be a mistake" (burden of proof not met; decision NOT made by Δ2). Reason and date recorded in `G5_CHECKPOINT_IDENTITY_AND_DELTA2_PROVENANCE.md` (CANDIDATE DECISION RECORD — 2026-12-06). Registry populated (`rhan_candidate_registry.json`).

---

## Amendment text (paste into OSF Update)

Amendment to osf.io/exfwh (CC0).

**1. Co-primary endpoints (Option B).** Under the approved contract, Δ1 (RHAN − prior-only detection baseline) and Δ2 (RHAN − DINOv2 prototype comparator) are CO-PRIMARY. The registered success criterion requires LCB95(Δ1) > +0.10 AND LCB95(Δ2) > +0.10. ECE (S-07) and Brier (S-08) are secondary. Neither co-primary endpoint is demoted to exploratory after observing results. The measured-variable name "Delta2 (secondary)" in the original registration is corrected to "Delta2 (co-primary)".

**2. DINOv2 prototype comparator.** Frozen artifact `G5_DINO_PROTOTYPE_FROZEN.json`, sha256 `e8f4999606cd7503d2951a894ccd17998fbc6a98459bd961fa83ab149bfde6d4`. Construction: R3 training only, 79 sequences (20 model-selection sequences excluded); per-category mean of L2-normalised DINOv2 tile features inside GT boxes; counts 62/64/64/64/64/64/64/58/56/64. Predecessor artifact `7479da68...` (model-selection-included construction) retained as NOT REGISTERED for audit trail. The freeze-recorded hash `c9fa32d8...` is stale and does not match any on-disk artifact.

**3. Confirmatory population and frame manifest.** 289 sequences, 1836 frames (sealed holdout after H-2 near-duplicate audit removed 27 of 316 reserved). `frame_manifest_sha256` = `4d02a0959721f224348c8744f9c71357161f0012621a9dc41576d0ba1dca02ee` (computed from manifest metadata without opening holdout frames; holdout status sealed, opened=False).

**4. Power at n=289 (holdout composition).** SE at holdout composition ≈ 0.019 (current estimate, superseding the 20-sequence-pilot figure of MDE 0.1566 / ~23% power). Power: ~67% at true Δ2 = 0.14; ~80% at true Δ2 = 0.148. Planning assumption Δ2 = 0.147 (sensitivity range [0.12, 0.16]); required n for 80% power ≈ 245 at Δ=0.147. An inconclusive Δ2 will be reported as underpowered with MDE, not as RHAN failing. (Earlier 20-sequence-pilot figures — 23% power, MDE 0.1566 — are superseded; see correction note in each affected report.)

**5. Five-checkpoint sweep disclosure.** All five checkpoints evaluated on the identical 99 expansion sequences under identical conditions (registered DINOv2 prototype, frozen calibration T = 0.4385987576976335, 10,000-resample bootstrap, seed 20261205):
   - `rhan_head_trained.pt`: Δ2 = 0.1480 (LCB95 0.0989)
   - `rhan_head_r3.pt`: Δ2 = 0.1360 (LCB95 0.0835)
   - `rhan_head_r3b.pt`: Δ2 = 0.0979 (LCB95 0.0464)
   - `rhan_head_r3c.pt`: Δ2 = 0.0996 (LCB95 0.0550)
   - `rhan_head_r2.pt`: Δ2 = 0.0327 (LCB95 −0.0037)
   No holdout sequence was accessed. The candidate checkpoint was NOT chosen by score; it was chosen by the registered-default decision rule (reason and date recorded separately).

**6. Candidate decision rule and date.** Decision (2026-12-06): candidate = `rhan_head_trained.pt` (content `1126ed94...`, file `fb3620e2...`). Rule applied: "default to what you registered, unless you can show that registering trained.pt was a mistake." Evidence reviewed (R3c comparator freeze predates the OSF snapshot; trained.pt carried forward from pilot/calibration defaults) did not conclusively show a registration mistake; burden of proof not met. Decision NOT made by Δ2. Reason and date written to `G5_CHECKPOINT_IDENTITY_AND_DELTA2_PROVENANCE.md` (CANDIDATE DECISION RECORD — 2026-12-06). Registry populated.

**7. Post-registration disclosure.** The 99 expansion sequences (790 frames) and the five-checkpoint sweep were run AFTER the first registration (osf.io/exfwh). They are disclosed here as pilot evidence collected post-registration, not part of the originally registered pilot. The original registration named `checkpoints/rhan_head_trained.pt` (sha256 `fb3620e2...`) as the candidate; this amendment records that this reference is retained (registered default).

**8. Reporting rules.** If Δ2 is inconclusive (LCB95(Δ2) ≤ +0.10), it will be reported as "RHAN not shown to beat the DINOv2 prototype by the +0.10 margin" with point estimate, interval, and MDE — not as RHAN failing. No post-hoc changes to endpoints, thresholds, margins, comparators, or bootstrap conventions will be made after observing results. Both co-primary endpoints must clear +0.10 for Option B pass.

**9. Calibration.** Frozen artifact `G5_CALIBRATION_ARTIFACT_FROZEN.json`: T = 0.4385987576976335, interpretation B (one-to-one matching), hash `7ff1132c1ccefd1eb792f581c75cbc6529ca2e573ea4230fac9732aa794506ac`, aligned with trained.pt (no refit required).

**10. Hold decision (owner decision, 2026-12-06).** The holdout (289 sequences / 1836 frames, sealed, opened=False) is KEPT SEALED. H-7 is NOT frozen. H-8 is NOT issued. The development result is labelled EXPLORATORY, not a confirmatory negative: Δ2 0.144–0.148, LCB ≈ 0.099, n = 99/119, not shown at +0.10 on development data; five-checkpoint sweep disclosed (trained.pt 0.1480/0.0989, r3.pt 0.1360/0.0835, r3b.pt 0.0979/0.0464, r3c.pt 0.0996/0.0550, r2.pt 0.0327/−0.0037). Reason: reserving the one-shot gate for an improved candidate.

**Conditions for reconsidering (spending the holdout):**
   - (A) A candidate demonstrates dev point Δ2 ≥ 0.15 AND LCB95(Δ2) ≥ +0.10 on development data (under the registered prototype, frozen calibration, registered bootstrap conventions), OR
   - (B) An explicit owner decision that trained.pt is final (no further candidate expected), recorded as an owner decision with reason and date.
   Until one of (A)/(B) holds, the holdout stays sealed and the development result stands as exploratory.

---

## Items NOT in this update (handled elsewhere)
- Sample size resolved to 289 (owner decision 2026-12-06); MDE/power stated in item 4.
- Conventions approved 2026-12-05 (PRNG pcg64, draw order per_category_sequential_integers, quantile linear, seed 20261205, 10,000 reps); record hash `635a9a520d407aa7675483bc3e0daa195b1b336d2ba6b52acdaf93795d4da469`.
- F-13 hashes: evaluator `638458ca...`, test_suite `608737ce...`, dependency_lock `8f4d1ee8...`, frame_manifest `4d02a095...`.

## Submission checklist
- [ ] Owner reviews this draft text.
- [ ] Owner submits via osf.io/exfwh → Update button (manual web action; no API).
- [ ] Record OSF update URL + timestamp in `G5_HOLDOUT_ACCESS_LOG.md` after submission.
- [ ] H-7 freeze: NOT performed (owner decision 2026-12-06: hold sealed; freeze only when a candidate clears the reconsideration conditions above or owner declares trained.pt final).
- [ ] H-8 trigger phrase: NOT issued (owner decision 2026-12-06: hold sealed). H-8 will be issued only after H-7 is frozen under (A) or (B) above.
- [ ] Holdout: SEALED (opened=False); no access; no re-runs except under crash policy.
- [ ] Development result labelled EXPLORATORY (Δ2 0.144–0.148, LCB ≈ 0.099, n=99/119); not a confirmatory negative.