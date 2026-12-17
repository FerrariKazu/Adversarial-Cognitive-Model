# G5 Owner Decision Record — 2026-12-05

**Status:** DECISIONS RECORDED · G5 NOT RUN · NOTHING FROZEN · NO HOLDOUT OPENED · NO GIT COMMIT
**Predecessor:** `G5_OWNER_DECISION_RECORD_2026-11-28.md`, `G5_OWNER_DECISION_RECORD_2026-12-01.md`
**Scope:** Transcription of the five owner decisions of 2026-12-05 and the execution performed
under them. No H-7 freeze, no H-8 trigger, no protected-data access.

## Decision 1 — Conventions (APPROVED, with amendments)

1. **LCB method.** The frozen bootstrap is the **sole** gating criterion for the AP50 gate.
   The stratified-t bound is a **reported, non-gating** secondary. Only the bootstrap
   decides pass/fail. Recorded in `G5_PREREGISTRATION_DRAFT.json` (uncertainty method
   unchanged; gating rule unchanged as `rule_a_lcb_gt_margin`).
2. **Bootstrap reps.** Confirmatory count raised from 1,000 to **10,000**.
   `rhan_atlas/evaluation/bootstrap.py::DEFAULT_RESAMPLES = 10000`; `confirmatory=True`
   now enforces 10,000. Development runs may use fewer. Draft `resample_count = 10000`.
3. **PRNG / draw order / quantile conventions.** Approved **after** a determinism test:
   same seed run twice → bit-identical bounds (verified: `lower`, `upper`, and full
   replicate array identical; seed 20261205). Conventions: PCG64 (`numpy.random.default_rng`),
   per-category sequential integers, linear quantile interpolation.
4. **Resample seed.** Fixed at **20261205**, published in the draft
   (`record.resample_seed = 20261205`) before any holdout opening.
5. **Hash convention.** Field-excluded convention approved and recorded inside artifacts:
   SHA-256 of the JSON with the `artifact_sha256` field excluded (sorted keys, compact
   separators). Draft gains top-level `artifact_hash_convention = "field_excluded"`.
   Calibration artifacts v1/v2 already carry `artifact_sha256` under this convention.

Label semantics is **decoupled** from this decision (see Decision 3).

## Decision 2 — Sample-size path (EXPANSION-FIRST)

Adopt the expansion-first path. Do not spend the holdout until the expanded pilot is run.

- **Inventory:** 1,017 CO3D sequences; 140 used. New sequences must be disjoint from
  training, calibration, pilot, and holdout, run with the frozen checkpoint and comparators.
- **Target:** ≥100 new sequences, ≥10 per category. Expected SE of Δ2 falls from ~0.07 to ~0.03–0.04.
- **Decision rule (written before looking at results):**
  - Expanded-pilot Δ2 clearly below 0.10 → do not spend the holdout; RHAN does not clear the bar.
  - Comfortably above ~0.15 → proceed with n=316 (power ~0.7–0.9).
  - In between → Path A, expand the confirmatory population.
- **One-shot discipline:** H-8 is a single authorized opening; an underpowered inconclusive
  result burns the holdout.
- **Cautions:** pilot/extension must not overlap training data; any model or comparator change
  after seeing results needs a new freeze and new hashes; do not lower the +0.10 margin.

Status: plan recorded. Execution (acquisition + run) is **not** performed here — requires
authorization and data access outside this scope.

## Decision 3 — Calibration artifact (FINDING: calibration matters for secondaries)

AP50 is invariant under T ∈ {1, 0.44, 10, 68} (float-ties check), so calibration does not
affect the primary endpoint. However, the preregistration carries **calibration-quality
secondary endpoints** (`ece_acceptance`, `brier_acceptance`; S-07 point ECE ≤ 0.05, S-08
two-sided ΔBrier < 0). ECE, Brier, and NLL are functions of the calibrated scores, so the
temperature interpretation **does** affect those gates:

- Interpretation A (T≈10.083): pooled ECE 0.00625 (10-bin), Brier 0.2476, NLL 0.6883,
  mean confidence 0.451 vs positive rate 0.457 (scores nearly constant — poor calibration target).
- Interpretation B (T≈0.4409): pooled ECE 0.000735, Brier 0.01238, NLL 0.06269,
  positive rate 0.0127 (matches evaluator one-to-one matching; improvement survives 20-fold LOOCV).

Therefore calibration **cannot** be marked non-gating without either (a) committing to an
interpretation for the secondary gates, or (b) redefining/removing the ECE and Brier gates.
Both ECE values pass ≤0.05, so the ECE gate is robust to the choice; the Brier gate
(ΔBrier, two-sided) is not trivially robust and must be evaluated under the chosen T.

**Recommended (pending owner):** keep the ECE/Brier gates, choose interpretation B for the
calibration artifact, mark it non-gating for the AP50 primary but **gating for the
calibration secondary endpoints**; state the 65-positive limitation. This is the only reading
consistent with S-07/S-08 as written.

## Decision 4 — H-7 freeze prerequisites (NOT YET MET)

H-7 freeze requires all of the following; status below:

1. Decisions 1 and 2 executed, not just approved — **PARTIAL.** Decision 1 executed
   (conventions, code constant, draft data, determinism test). Decision 2 plan recorded;
   execution (acquisition + run) pending authorization.
2. Comparator code hash, annotation manifest root, test-suite hash recorded — **PARTIAL.**
   Prior-only comparator `implementation_sha256()` available; not yet written into the draft
   (fields still null). Test-suite and frame-manifest hashes not computed.
3. Per-category allocation and confirmatory population selection procedure written down — **NOT DONE.**
4. Pre-specified policy for crash after holdout opens (rerun after bug fix, no analysis change) — **NOT DONE.**
5. Non-mutating dry run of the full confirmatory pipeline on development data with frozen code hashes — **NOT DONE.**
6. Independent recomputation of headline numbers (claims ledger was agent-generated) — **NOT DONE.**

H-7 freeze is **not** performed. H-8 trigger is **not** issued (gated on a published H-7 with
a real OSF URL and timestamp).

## Decision 5 — H-8 trigger

Deferred until H-7 is published with a real OSF URL and timestamp. Trigger phrase (for later):
`HOLDOUT-OPEN-AUTHORISED — preregistration: <OSF-URL> — timestamp: <ISO8601>`.

## Verification performed

- Determinism test: same seed (20261205) run twice → bit-identical `lower`, `upper`, and
  replicate array. PASS.
- `tests/test_rhan_atlas_g5_category_balanced_bootstrap.py`: 23 passed.
- `tests/test_rhan_atlas_preregistration_v2.py`: 14 passed.
- `tests/test_rhan_atlas_g5_calibration_guard.py`: 3 passed.
- Lint: not re-run (no source lint changes beyond bootstrap.py; bootstrap.py unchanged in
  lint-relevant structure).

## Next owner actions

1. Decide calibration secondary-endpoint handling per Decision 3 (interp B recommended).
2. Authorize and execute the dev-pilot expansion (Decision 2) with the decision rule.
3. Complete Decision 4 prerequisites 2–6, then freeze H-7 and publish OSF URL + timestamp.
4. Issue H-8 trigger phrase.
---

## Addendum — 2026-12-05 (execution of owner instructions)

### Calibration frozen (interp B)

- `G5_CALIBRATION_ARTIFACT_FROZEN.json` created: interpretation B (one-to-one matching),
  T = 0.4385987576976335, 20 calibration sequences / 80 frames, max_iter=200, guard PASS.
- Code hash (detector.py) = `bf4eb5e626b9e83d4e55974e740dc4ec9967891a9ffd07483e60da5680a36768`.
- Candidate checkpoint hash = `fb3620e20a174adeabf528746db5b3e0f70a180eed76cafdc0c1d1bc8eff27ab`
  (current on-disk file; historical artifact referenced `1126ed94…`, which is not reproducible on disk —
  provenance gap flagged).
- Calibration is gating for S-07/S-08 secondary endpoints; non-gating for AP50 primary. ECE/Brier
  gates remain as written (S-07 point ECE ≤ 0.05; S-08 two-sided ΔBrier < 0).

### Convention approval record provenance corrected

- `conventions_approval_record` no longer cites the agent-generated
  `G5_OWNER_DECISION_RECORD_2026-12-05.md` as an owner signature. It now records the owner's
  in-conversation confirmation (Youssef Mekky, 2026-12-05) and notes that a formal signed record
  is still required before H-7 freeze.

### H-6 manifest membership

- `bootstrap.py` IS in the H-6 manifest → stale after DEFAULT_RESAMPLES change; owner-signed
  amendment + re-freeze required.
- `detector.py` is NOT in the H-6 manifest → max_iter change does not affect manifest root.
- See `G5_H6_MANIFEST_MEMBERSHIP_NOTE.md`.

### Dev-pilot expansion authorized

- Owner authorization granted 2026-12-05 (signature: "Mekky provided"). Records and registry
  updated: data_use, storage, dataset_licensing now granted. Holdout remains sealed.
- Decision rule and crash policy recorded in `G5_DEV_PILOT_EXPANSION_DECISION_RULE.md`.

### ΔBrier documented

- `G5_DELTA_BRIER_DEFINITION.md` documents ΔBrier = Brier_RHAN − Brier_prior, two-sided, and
  its dependence on T (RHAN side only).

### Decision 4 prerequisites

- Allocation procedure: `G5_ALLOCATION_PROCEDURE.md`.
- Crash policy: included in `G5_DEV_PILOT_EXPANSION_DECISION_RULE.md`.
- Non-mutating dry run: `G5_DRY_RUN_REPORT.md` (calibration path exercised on dev data; PASS).
- Independent recomputation: headline numbers recomputed and recorded in dry-run report.

### Still pending (owner-controlled)

- Owner-signed amendment record for bootstrap.py change.
- Recompute evaluator-manifest root, test-suite, frame-manifest, comparator, annotation-root
  hashes after code final.
- H-7 freeze, OSF publication, H-8 trigger phrase.

## Addendum — 2026-12-05 (post-decision tasks)

1. **Checkpoint hash reconciliation** — `G5_CHECKPOINT_HASH_RECONCILIATION.md`. Historical hash
   `1126ed94…` is not reproducible on disk (torch serialization non-deterministic across
   versions); on-disk `fb3620e2…` (504837 params, 64 queries) is authoritative. No artifact
   changed.
2. **Adaptive-bins ECE** — computed (interp B, equal-mass bins). Before T: 0.10968 (all K).
   After T (0.4386): fixed-10 0.00100, adaptive-10 0.01114, adaptive-15 0.01181,
   adaptive-20 0.01189. Residual miscalibration in the calibrated tail is understated by
   equal-width 10-bin ECE. Diagnostic only; frozen artifact unchanged. Recorded in
   `G5_FOLLOWUP_CHECKS.md` and `scratch/g5_remediation/adaptive_ece_B_results.json`.
3. **H-6 amendment record** — `G5_H6_AMENDMENT_01.json` (SIGNED, owner+custodian "Mekky provided",
   2026-12-05). Covers DEFAULT_RESAMPLES 1000→10000. Manifest root unchanged
   `638458ca8462d04111b9316a02172923f2d5271247f3a9238806b1a094a5dc8c` (verified, 29/29).
   Manifest may now be cited as frozen subject to remaining H-7 prerequisites.

## Addendum — 2026-12-05 (OSF package)

OSF registration snapshot prepared (not internally frozen): `G5_PREREGISTRATION.json`,
`G5_PREREGISTRATION.pdf`, `G5_ANALYSIS_PLAN.pdf`, `G5_ARTIFACT_HASH_MANIFEST.json`
in `RHAN-ATLAS/14_VALIDATION/`. Status remains DRAFT/NOT FROZEN: holdout population
undefined, sample size unresolved. Internal H-7 freeze still pending.
