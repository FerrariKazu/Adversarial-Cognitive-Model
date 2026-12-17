# G5 H-7 Statistical Readiness Reconciliation

**Status:** DRAFT NOT FROZEN · OWNER DECISIONS PENDING

**Correction (2026-12-06, owner decision: holdout sealed):** The 20-sequence-pilot figures "~23% power / MDE 0.1566" cited in this document are superseded. Current estimate at holdout composition: SE ≈ 0.019, power ~67% at true Δ2 = 0.14, ~80% at 0.148. The 23%/0.1566 figures remain as historical 20-seq-pilot arithmetic; do not use them for current planning. Development result labelled EXPLORATORY (Δ2 0.144–0.148, LCB ≈ 0.099), not a confirmatory negative.

## Fields completable from verified artifacts

- Candidate checkpoint identity: hash 1126ed94032f169cf14bb6e5d55b92ad8279fbcb7b038d48724d7aa091d90a80 (`G5_RHAN_TRAINING_RESULTS.json`).
- Comparator: prior-only baseline + DINOv2 prototype (names in `G5_POST_TRAINING_AUDIT.json`); code hash NOT recorded (gap).
- Calibration artifact: exploratory `G5_CALIBRATION_RESULTS.json` (sha256 cb9f5493... field-excluded convention); corrected v2 `G5_CALIBRATION_RESULTS_v2.json` (sha256 2c23f2b8...); label semantics unresolved (independent workstream, not on G5 critical path).
- Dataset identity: `G5_DEV_SPLIT_MANIFEST.json` (sha256 d05e0837...); annotation manifest root (hash not recorded).
- H-6 evaluator manifest root: sha256 0657f33b... (from earlier context); test suite sha256 not recorded in draft.
- Metric definitions: AP50, S-02 estimand (category-balanced macro of per-sequence AP50), IoU>=0.5, one-to-one matching.
- IUT procedure: Option B (both LCBs > +0.10).
- One-sided significance level: 0.05.
- Power assumptions: alpha 0.05, power 0.80, margin 0.10.
- Sample size: UNRESOLVED (null). Planning: 2354 pooled / 1390 two-stage optimistic. Holdout capacity 316.
- MDE: 0.1566 (at 316, one-sided).
- Per-category allocation: 2 per category in pilot; confirmatory allocation pending owner decision.
- Bootstrap conventions: 1000 reps (confirmatory), PCG64, per-category sequential integers, linear quantile. Conventions APPROVAL PENDING (conventions_approved=false).
- PRNG: pcg64 (implementation record, not owner-approved).
- Draw order: per_category_sequential_integers (implementation record).
- Quantile: linear (implementation record).
- Missing-data semantics: empty GT excluded; abort_on_failure.
- Holdout selection: sealed, custodian Youssef Mekky; H-8 not opened.

## Fields requiring owner decisions

- Label semantics (A vs B vs C) for calibration — independent workstream; does NOT gate prereg hashes.
- Sample size resolution path (expand dev pilot first, then choose A or B).
- Convention approval (PRNG/draw order/quantile).
- Resample seed.
- Public timestamp for freeze.

## Ordered decisions (per review)

1. **Sample-size path and design effect:** Expand development pilot (1017 sequences available, 140 used) before committing to Path A or B. If proceeding with 316, preregister inconclusive condition 2 as underpowered with MDE. Do not lower +0.10 margin.
2. **LCB method:** Keep frozen bootstrap as primary; add stratified-t bound as prespecified secondary.
3. **Calibration scope:** Decouple from G5 (invariance confirmed: AP50 unchanged under T∈{1,0.44,10,68}). If calibration target needed, choose B (one-to-one matching); interp C (soft IoU) unevaluated.
4. **Fix artifacts and fill hashes:** Mechanical, after 1–3.
5. **H-7 freeze:** Owner action, one-way.
6. **H-8 trigger:** Owner action. G4 certification and R4f-C1 run on separate tracks, not unlocked by G5 holdout.

## Corrections (per review)

- Two-stage sample size uses category stratification, not pairing.
- Observed pilot Δ2 (0.1208) is not the target; target is +0.10 margin.
- H-8 opens holdout data only; R4f-C1 and G4 certification are separate tracks.

## Conclusion

H-7 cannot be frozen: sample size unresolved, calibration invalid, conventions unapproved, identity/hash fields incomplete. Shortest route: owner decisions above, then freeze, then H-8 trigger phrase.
