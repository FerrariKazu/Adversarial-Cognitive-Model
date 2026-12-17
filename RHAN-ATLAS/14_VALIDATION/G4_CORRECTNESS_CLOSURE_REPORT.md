# G4 Correctness-Closure Report — FL-RBPF

**Status:** CORRECTNESS-CLOSURE REPORT · **Date:** 2026-12-04
**Scope:** focused G4 correctness investigation per owner request. No Wave 4 work,
no threshold changes, no model training, no Git commits, no protected G5/R4f-C1
access. Canonical ADRs are not modified; the proposal contract is frozen only by
the accompanying proposed ADR (`16_ARCHITECTURE_DECISIONS/ADR_017_ASSIGNMENT_PROPOSAL_CONTRACT.md`),
which is awaiting approval.

## 1. Constraints honoured

- Read-only with respect to production inference code; no algorithm changed.
- No access to protected G5 or R4f-C1 populations.
- No Wave 4 start, no threshold change, no model training, no Git commit.
- Canonical ADRs not modified; the proposal-contract ADR is created as a
  *proposed* (unapproved) document only.
- Historical M5/R4 artifacts untouched.

## 2. What is already fixed (C1-C, 2026-11-27)

Verified by reading `rhan_atlas/belief/filter.py`, `rhan_atlas/inference/mh.py`,
`rhan_atlas/inference/weights.py`, and the forensic report.

1. **Constant MH target removed.** `_rejuvenate_current` no longer passes
   `lambda state: 0.0`. `_current_epoch_target` evaluates the exact current-epoch
   log-joint from stored predicted states (assignment prior, detector channel,
   geometry/clutter channel, existence/miss term) using the same enumeration as
   the filter. Verified by the C1-C note and the forced-resampling ablation
   (MH no longer degrades T=1/T=2 marginals after the fix).
2. **Retained-lag target implemented** (`_lag_target`) for small G4-style cases:
   re-evaluates every retained epoch from `LagEpochRecord`, propagating updated
   Gaussian states forward; enumeration cached per record. Birth-structure
   consistency enforced by rejecting proposals referencing absent entities.
3. **Separate MH acceptance draw.** `mh_step` no longer reuses the kind-selection
   uniform for acceptance (`acceptance_draw` is a separate `rng_reassignment`
   draw). Detailed-balance test
   `test_mh_transition_matrix_satisfies_detailed_balance` passes.
4. **Weight accounting verified** to `2.84e-14` max abs assignment log-joint and
   `1.78e-15` partition function over 100 independent T=1 cases.
5. **UKF continuous update** agrees with the dense Kalman reference to numerical
   precision (G3 path).
6. **Support above the `1/N` floor** is computed in the harness
   (`support_failures_above_floor`).
7. **Checkpoint/resume determinism** (export/import, cross-process restart) verified.
8. **Independent exact smoother** implemented and tested (discrete smoothed KL
   median 0.00625 on 80 epoch comparisons).

Tests: `tests/test_rhan_atlas_c1_probabilistic.py` 11/11 pass;
`tests/test_rhan_atlas_wave2_*.py` 45/45 pass (run 2026-12-04).

## 3. What remains incorrect or unsupported

### 3.1 MH target domain limitations (code, not a defect in the fixed domain)

- `_lag_target` does **not** represent death transitions or proposition-factor
  likelihoods. When those are present the filter falls back to the exact
  current-epoch target. A full factor-aware fixed-lag target remains open.
- `_rejuvenate_current` hard-codes `use_full_lag = False`; there is no
  configuration flag to enable the retained-lag target even for diagnostics.
  Production MH therefore rejuvenates only the current epoch, so T=2 history
  diversity is not directly repaired by MH.
- Birth-structure summary (`born`/`entity_ids`) is **not rewritten** by a
  birth-changing MH move; only the destination grid changes.
- No test directly asserts that `_current_epoch_target` differs from a constant
  or equals `_evaluate_one_assignment`'s log-joint; the constancy defect was
  found by ablation, not by a unit test.

### 3.2 Proposal contract mismatch (AI-007) — owner decision required

- Production samples from the **posterior** proposal (`log w = log Z`,
  `k_actual = 1`); `IMPORTANCE_WEIGHTING.md` v1.1 specifies the **uniform**
  proposal (`q_a = 1/K_actual`, `+log K_actual`). The `weights.py` docstring
  still claims the uniform proposal.
- The Γ term in `IMPORTANCE_WEIGHTING.md` §2 is ambiguous: correct only under
  the uniform contract with an explicit `q_Γ`, and must be omitted under the
  posterior contract.
- Consequence: at T=1 every particle receives the same `Z`, `ESS = N` exactly,
  and resampling/MH never trigger — the path the G4 contract is supposed to
  exercise is not exercised by construction under the posterior contract.
- Resolution proposed in `ADR_017_ASSIGNMENT_PROPOSAL_CONTRACT.md` (Option A
  recommended, Option B available). **Not approved; no canonical doc changed.**

### 3.3 Support diagnostics (harness-level, not algorithm-level)

- **Raw support failures** (`support_failures`) include labels with probability
  `≤ 1/N` that cannot be sampled reliably by any finite-`N` set. This count is
  not a support failure in the Monte Carlo sense (forensic report §2.2,
  register D.3).
- **Above-floor count** (`support_failures_above_floor`) is the meaningful
  diagnostic, but it can still be nonzero by chance and is not yet given an
  acceptance form.
- **Missing-entity reporting is implicit.** In `g4_forensics.py`, a missing
  exact entity contributes `cont_error = 1.0` and is counted locally as
  `missing_cont`, but that count is **not stored in the case result dict** and
  is therefore absent from aggregate reports. The C1-C harness
  (`g4_flrbpf_kl.py`) does not compute missing entities at all.
- **No coverage metric** for G4 (contrast with G3's coverage in
  `g3_nees.py`). Neither entity coverage (fraction of exact entities present in
  filter support) nor assignment-history coverage (fraction of exact histories
  with nonzero empirical mass) is reported.
- **Full-assignment KL** is reported alongside per-detection KL but compared
  against a threshold (V-01 `median KL < 0.01`) designed for a low-dimensional
  marginal. The large T=2 full-assignment KL is expected support growth, not
  necessarily a filtering error, and must be reported separately, not treated as
  a threshold failure.

### 3.4 T=2 sample size and tail stability

- The original and post-C1-C runs use 200 T=2 cases. The forensic report
  (§7, §8) shows T=2 does not improve monotonically with `N` on small subsets
  and that seed-to-seed variation is material. 200 cases is insufficient for a
  stable p95/p99 tail statement. The forensic report explicitly recommends
  increasing the T=2 case count.

### 3.5 No direct test of MH target non-constancy

- The detailed-balance test uses a synthetic target. There is no test asserting
  that `_current_epoch_target` (a) varies across distinct assignments and
  (b) equals `_evaluate_one_assignment`'s log-joint. The constancy defect was
  discovered by ablation.

## 4. Owner decisions required

1. **Proposal contract** (ADR-017): Option A (posterior, recommended) vs
   Option B (uniform). Until frozen, G4 evidence is generated under a contract
   the normative document does not describe.
2. **Support criterion restatement.** The proposed "zero support failures"
   criterion cannot be met at finite `N` for labels below `1/N`. The owner must
   decide the acceptance form: above-floor count threshold, coverage criterion,
   or a stated tolerance. This is a criterion decision, not a threshold-value
   change (thresholds remain frozen).
3. **AI-018 (boundary checkpoint semantics).** Whether the checkpoint at `τ`
   after MH is "forward filtering after rejuvenation within the lag" and how the
   smoothing reweight excludes epoch-`τ` factors. Interacts with G4/G6-S.
4. **Whether T=1 must exercise resampling/MH.** Under the posterior contract it
   does not; this affects V-09 (rejuvenation) and whether a forced-resampling
   diagnostic is a gate requirement or an optional diagnostic.
5. **T=2 threshold applicability.** V-01 states `median KL < 0.01` over 1000
   synthetic small problems without distinguishing T. The owner should state
   whether the same `0.01` applies to T=2 per-detection KL or whether T=2 is
   reported as a separate, advisory quantity.

## 5. Minimum defensible G4 rerun (conditions)

All thresholds remain frozen (V-01 `median KL < 0.01`; V-02..V-10 unchanged).
No particle-budget or threshold change.

### 5.1 Preconditions

- ADR-017 approved and the chosen contract frozen in `IMPORTANCE_WEIGHTING.md`,
  `weights.py`, and (if Option B) `filter.py`.
- Support criterion restated per §4.2 (documentation amendment; no threshold
  value change).
- AI-018 decision recorded (at least a stated interim position) because it
  affects whether MH at `τ` is in scope.
- Harness updated to store and report `missing_entity_count` and a coverage
  metric (see §5.4) — this is a harness change, not an algorithm or threshold
  change, and must land before the rerun so the evidence is complete.

### 5.2 Algorithm / harness

- Use `RHAN-ATLAS/14_VALIDATION/harness/g4_flrbpf_kl.py` (C1-C exact reference)
  unchanged in algorithm; no production inference change.
- Particles: 512 (unchanged).
- Seeds: fixed protocol via `G4_SEED_OFFSET`; record the offset and the master
  RNG seed (`20260426 + offset`) in the report header.
- Execution: 8 independent single-threaded batches, 125 T=1 + 25 T=2 per batch
  (as before), aggregate with `g4_aggregate.py` or equivalent.

### 5.3 Sample sizes

- T=1: 1000 cases (existing, unchanged).
- T=2: **at least 500** (recommended 1000) cases for a stable tail estimate,
  given the forensic report's finding that 200 is insufficient. The harness
  already supports `G4_T2_TARGET`.

### 5.4 Required report fields (in addition to current)

Per case (already present unless noted):
- `per_det_kl`, `assign_kl`, `cont_error`, `support_failures`,
  `support_failures_above_floor`, `ess`, `max_weight`, `unique`,
  `resampled`, `mh_performed`, `acceptance`.
- **NEW:** `missing_entities` (count of exact entities absent from filter
  support) — must be stored, not only folded into `cont_error = 1.0`.
- **NEW:** `entity_coverage` = (exact entities present in filter support) /
  (exact entities in the exact posterior).
- **NEW:** `assignment_history_coverage` = (exact assignment histories with
  nonzero empirical mass) / (exact assignment histories).

Aggregate:
- Median/p95/p99/max/mean for `per_det_kl`, `assign_kl`, `cont_error`,
  `tv`, `max_abs`.
- Totals for `support_failures`, `support_failures_above_floor`,
  `missing_entities`.
- Means for `entity_coverage`, `assignment_history_coverage`, `ess`,
  `unique`, `max_weight`.
- Fractions `resampled`, `mh_performed`.
- Acceptance-rate medians (reassignment and swap).

### 5.5 Diagnostic (not the gate result)

- Run the forced-resampling ablation (§6.1/§6.2 of the forensic report) with
  the fixed MH target on the same case set, with and without MH, and report
  per-detection and full-assignment KL. This exercises the contract by
  construction under the posterior proposal and verifies MH does not degrade
  marginals (the defect found and fixed in C1-C).
- Report separately; do not fold into the gate metric.

### 5.6 Pass / fail statement (unchanged thresholds)

- **PASS** requires median per-case max-per-detection KL `< 0.01` (V-01) for
  T=1 (and for T=2 if the owner states the same threshold applies; otherwise
  T=2 is reported as advisory).
- Support criterion per the restated form (§4.2), above-floor count and
  coverage reported.
- Continuous error reported with `missing_entities` separated.
- Full-assignment KL reported but not compared to the 0.01 threshold.
- No threshold, particle budget, or case generator changed.

## 6. Independent review of implementation and proposed test protocol

### 6.1 Implementation review findings

- `_current_epoch_target` is exact in the supported domain (unit survival, no
  factors) and returns `-inf` on missing record or unmatched choices. It uses
  the same `_evaluate_one_assignment` and enumeration as the filter. No constant
  target remains (`grep` of `filter.py` shows no `lambda` target).
- `_lag_target` is correct but unsupported for death/factors and disabled;
  production MH cannot repair T=2 history diversity. This is a documented
  limitation, not a silent defect, but it means G4 T=2 failure is not
  addressable by the current MH path.
- Weights implement the posterior proposal consistently (`k_actual = 1`,
  measurement channels zeroed because `log_z` already includes them;
  `assert_accounting` passes). The docstring in `weights.py` is stale and must
  be fixed at contract freeze.
- MH `mh_step` uses separate acceptance draw; detailed balance verified on a
  synthetic enumerated space. No production test exercises MH on the real
  filter path.
- Resampling uses ESS trigger `0.5N` and systematic resampling; consistent with
  `IMPORTANCE_WEIGHTING.md` §6.

### 6.2 Proposed test protocol review

- The harness (`g4_flrbpf_kl.py`) correctly uses the independent exact
  reference and reports per-detection, full-assignment, and continuous errors.
- **Gap:** missing-entity count and coverage are not reported (§3.3). The
  rerun must add them (§5.4) before evidence is collected.
- **Gap:** no forced-resampling diagnostic is in the default harness path; it
  exists only as a manual ablation. The rerun must run it (§5.5).
- **Gap:** no direct unit test of `_current_epoch_target` non-constancy or
  equality with `_evaluate_one_assignment`. Recommend adding such a test at
  contract freeze (not required for the rerun, but needed to prevent regression).
- **Gap:** T=2 case count (200) is below the stability recommendation. Must
  increase (§5.3).
- The protocol does not access protected data and does not change thresholds —
  compliant with constraints.

### 6.3 Recommended (not implemented) test additions

1. `test_current_epoch_target_is_not_constant`: build a small case, enumerate
   two distinct assignments, assert `_current_epoch_target` differs and equals
   `_evaluate_one_assignment(... )["log_joint"]`.
2. `test_forced_resampling_does_not_degrade_marginals`: run the small-case
   ablation with forced resampling ± MH and assert per-detection KL does not
   increase beyond a stated bound (the C1-C fix).
3. Harness: store `missing_entities`, `entity_coverage`,
   `assignment_history_coverage` in the case result dict and aggregate.

These are recommendations; they are not implemented in this investigation
because the request is diagnostic and no code changes were authorized beyond
the report and proposed ADR.

## 8. Owner decisions recorded (2026-12-04)

### 8.1 Proposal contract — ADR-017 APPROVED, Option A

Owner approved Option A (posterior proposal) on 2026-12-04. ADR-017 status is
now APPROVED. `IMPORTANCE_WEIGHTING.md` v1.2 and the `weights.py` docstring
were amended in this pass to match production (`log w = log Z`, no `Γ` term,
no `+log K_actual`, `k_actual = 1`). Option B is rejected for this programme.
No change to `filter.py`.

### 8.2 Support criterion — three-way separation (no new threshold invented)

The support diagnostics must distinguish three scientifically distinct
problems; they must not be treated as equivalent failures:

1. **Finite-sample omission** — a theoretically valid state is absent from the
   finite particle sample (expected under Monte Carlo at finite N).
2. **Below-floor omission** — an extremely low-probability state is missed
   because the particle budget cannot reliably represent it (expected for
   `p ≲ 1/N`; register D.3).
3. **Structural proposal-support violation** — the proposal mechanism genuinely
   excludes a state that has positive probability under the target distribution
   (a real defect, if present).

Required report fields (replacing the single `support_failures` count):

- `support_omissions_raw` (current `support_failures`): every exact label with
  `p > 1e-9` and zero empirical count (diagnostic only).
- `support_omissions_above_floor` (current `support_failures_above_floor`):
  restricted to `p > 1/N`.
- `structural_proposal_support_violations`: count of labels with `p > 1/N`
  whose absence is attributable to the proposal excluding a positive-probability
  state (requires per-label proposal-mass check; new diagnostic).
- `entity_coverage`: fraction of exact entities present in filter support.
- `assignment_history_coverage`: fraction of exact assignment histories with
  nonzero empirical mass.
- `expected_finite_sample_coverage`: under the exact reference distribution, the
  expected fraction of labels above the `1/N` floor that receive at least one
  particle at N=512 (i.e. `1 - (1-p)^N` averaged over labels with `p > 1/N`),
  reported as the Monte Carlo baseline against which the observed coverage is
  compared.

No new numerical threshold is invented. The existing frozen acceptance
condition (G6-S §4: "zero support failures") is interpreted by its
preregistered definition; because that definition is ambiguous at finite N
(raw count vs. above-floor vs. structural), this three-way restatement is
recorded as the explicit decision before the gate is evaluated.

### 8.3 AI-018 interim position (checked against AI-018 and G6-S)

**Interim position (owner):** a checkpoint at time `τ` represents the
forward-filtering posterior after incorporating all evidence available through
`τ`, including any valid rejuvenation targeting that same posterior. Evidence
through `τ` contributes exactly once. When computing a smoothed posterior using
future observations, the additional reweighting accounts for evidence after `τ`
only, never re-counting factors already incorporated at `τ`.

**Check against AI-018:** AI-018's tension arises because the documented MH
target is the lag posterior given factors through `t` (future-inclusive), which
would fold future evidence into the `τ` marginal. The interim position resolves
this by requiring rejuvenation to target the **forward posterior at `τ`**, not a
future-inclusive lag posterior. This is consistent with current production,
which uses the exact current-epoch target (`_current_epoch_target`) and has
full-lag rejuvenation disabled. It is **not** consistent with the normative MH
design text in `RESAMPLING_AND_REJUVENATION.md` and `FL_RBPF_SPECIFICATION.md`,
which define the MH target as the lag posterior through `t`. Recording the
interim position as authoritative therefore requires either (a) amending those
normative documents to restrict the MH target to the forward posterior at `τ`,
or (b) restricting full-lag rejuvenation to epochs `> τ`. Until one of (a)/(b)
is chosen, the interim position is recorded as a **proposed** resolution of
AI-018, not a closed one.

**Check against G6-S:** G6-S (synthetic) does not address checkpoint semantics;
no conflict. G6-S does require MH rejuvenation proposal/acceptance sanity
(§2), which remains satisfied by the current-epoch target path. No change to
G6-S scope.

### 8.4 T=1 exercise of resampling and MH — NO

Under the frozen posterior contract, ESS = N at T=1 (every particle receives
the same Z), so resampling and MH do not naturally trigger. This is not a
defect. T=1 is evaluated under the normal posterior contract; T=2 under normal
production; forced-resampling experiments are run separately as diagnostics and
are **not** mixed into gate results.

### 8.5 T=2 KL threshold — YES, same threshold, reported separately

Owner decision: the same per-detection KL threshold applies,
`median(KL) < 0.01`, and T=2 is reported separately rather than hidden in an
aggregate.

**V-01 preregistration check:** `PROBABILISTIC_VALIDATION.md` V-01 specifies
"1000 synthetic small problems | median KL < 0.01" without stating a horizon.
G6-S §4 (G4 KL protocol) explicitly includes T=2 (N≤2, M≤2) with the same
proposed thresholds (median < 0.01, p95 < 0.05, p99 < 0.10). The owner's
decision to apply the same 0.01 threshold to T=2 is therefore consistent with
the preregistered G6-S scope; the only gap was that V-01 itself did not state
the horizon, which is now recorded here. T=2 is not reclassified as advisory.

### 8.6 Consequences for the rerun

- Pass criterion: median per-case max-per-detection KL < 0.01 for **both** T=1
  and T=2 (V-01 / G6-S thresholds), reported separately.
- Support criterion evaluated per the three-way restatement in §8.2.
- Forced-resampling MH diagnostic run separately (§5.5 of the original report),
  not mixed into gate results.
- No new threshold invented; existing frozen thresholds interpreted by their
  preregistered (G6-S) definition.

## 7. Verdict

- G4 remains **FAIL** against the proposed (frozen) thresholds under current
  evidence. The C1-C corrections fixed the constant MH target and the separate
  acceptance draw, and verified weight accounting to `1e-14`, but did not change
  the measured KL outcome.
- Closure requires: (a) owner approval of ADR-017 (proposal contract), (b)
  restatement of the support criterion, (c) AI-018 position, (d) harness
  additions for missing-entity/coverage reporting, (e) an adequately sized
  T=2 rerun (≥500 cases) with the diagnostic forced-resampling run.
- No production code, threshold, or gate verdict was changed by this
  investigation. G5 and R4f-C1 were not accessed.
