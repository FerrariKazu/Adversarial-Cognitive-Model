# G4 — Birth-History P3 Mathematical Validation

**Date:** 2026-12-04  
**Status:** G4 remains **FAIL**. This document is analysis and controlled-prototype evidence only. No production inference code, threshold, particle budget, checkpoint semantics, or gate verdict is changed.  
**Preserved contract:** ADR-017 Option A (`q_a = p(a|T)p(z|a)/Z`, `log w = log Z`, `k_actual = 1`), 512 particles, original thresholds, frozen seeds/manifests.  
**Companion reports:** `G4_T2_PARTICLE_HISTORY_FORENSIC_REPORT.md`, `G4_BIRTH_HISTORY_RECOVERY_DESIGN.md`.

---

## 1. Stage-resolved failure counts

Instrumented production path (512 particles, T=2, 20 deterministic cases, seeds `777`). For each missing exact birth `b0_*`, the stage at which it first disappears was recorded.

| Stage | Event | Missing births first lost here (20 cases) |
|---|---|---|
| 1 | Birth assignments proposed (`enumerate_assignments` emits `B`) | 0 (never excluded by proposal support in the cases traced) |
| 2 | Birth assignments sampled (`rng["assignment"].choice`) | **6 / 6** (100% of missing births) |
| 3 | Weighting (`normalize_log_weights`) | 0 |
| 4 | Pre-resampling set | 0 |
| 5 | Resampling (`systematic_resample`) | 0 in traced cases (ESS above trigger in all 20) |
| 6 | Current-epoch MH (`_rejuvenate_current`, full lag disabled) | 0 (cannot reintroduce) |
| 7 | Epoch-1 entry | 0 (loss already complete) |

**Classification of the 6 missing births:**

- Never proposed: 0
- Proposed but never sampled: **6**
- Sampled but eliminated by weighting: 0
- Sampled but eliminated by resampling: 0
- Present after resampling but lost later: 0

**Conclusion:** the dominant mechanism is stage-2 independent per-particle sampling of a multiplicatively growing history space, not weighting, resampling, MH, or checkpointing. Resampling loss is possible in ESS-degenerate cases (not observed in the 20 traced small cases, all of which had ESS above trigger) and is a secondary mode.

---

## 2. Systematic-resampling analysis

### 2.1 Why `1-(1-π)^N` is not applicable

The design report used the multinomial survival formula `1-(1-π_h)^N`. The production implementation uses **systematic resampling** (`systematic_resample` in `rhan_atlas/inference/resample.py`): one uniform draw `u ~ U(0,1/N)`, positions `(u+k)/N`, `k=0..N-1`, with indices found by `searchsorted` on the cumulative weights.

For a single particle of weight `w_i`, the number of grid positions falling in its cumulative interval of length `w_i` is:

- If `N w_i ≥ 1`: at least one position hits for every `u` → inclusion probability **1**.
- If `N w_i < 1`: inclusion probability **N w_i**.

So for one particle the inclusion probability is `min(1, N w_i)`, not `1-(1-w_i)^N`.

### 2.2 History-level (set) inclusion

A birth history `h` is represented by a *set* of particles with total mass `π_h`. Under systematic resampling, the selected set is a function of the random shift applied to a regular grid over the *cumulative* order of all particles. The inclusion probability of `h` is therefore:

- At most `min(1, N π_h)`, with equality only when the particles of `h` occupy a contiguous block in cumulative-weight order.
- Strictly less than `min(1, N π_h)` when the particles of `h` are fragmented into multiple small intervals, each narrower than the grid spacing `1/N`.

**Consequence:** a high-mass history (`π_h > 1/N`) is guaranteed at least one copy only if its particles are contiguous; fragmentation can make it missable even above the `1/N` floor. This is a structural property of systematic resampling, independent of the multinomial formula. The multinomial formula `1-(1-π)^N` overestimates survival for fragmented high-mass histories and underestimates the guaranteed inclusion for contiguous ones.

### 2.3 Separation of sampling vs. resampling

- **Proposal sampling (stage 2)** draws `a_t` from `q_a = p(a|T)p(z|a)/Z` per particle. This is where birth support is created or not.
- **Resampling (stage 5)** only selects among particles already carrying histories; it cannot create a birth absent from the pre-resample set. Forced resampling re-runs the same selection with a different `u` and cannot recover an absent history (paired 50 T=2 cases: 0 missing-entity improvements).

These two stages must be analyzed separately; the design report's `1-(1-π)^N` conflated them.

---

## 3. P3 — joint two-epoch block sampling: independent verification

### 3.1 Derivation audit

The exact two-epoch posterior (for `T=2`, survival probability 1, no factors) is

```
p(a_0, a_1 | z_0, z_1, x_{-1}) ∝
  p(a_0 | x_{-1}) p(z_0 | a_0, x_{-1})
  p(a_1 | x_0(a_0)) p(z_1 | a_1, x_0(a_0)) .
```

P3 proposes

```
q_{a_{0:1}}(a_0,a_1 | x_{-1},z_0,z_1) =
  [p(a_0|x_{-1}) p(z_0|a_0,x_{-1})
   p(a_1|x_0(a_0)) p(z_1|a_1,x_0(a_0))] / Z_{0:1}
```

with `log w_{0:1} = log Z_{0:1}`. Audit of all required factors:

| Factor | Present in P3 derivation? | Evidence |
|---|---|---|
| Epoch-0 assignment prior `p(a_0|x_{-1})` | Yes | `assignment.log_weight` in `_evaluate_one_assignment` (epoch 0) |
| Epoch-0 observation likelihood `p(z_0|a_0,x_{-1})` | Yes | detector/geometry/clutter/miss terms (epoch 0) |
| Epoch-1 assignment prior `p(a_1|x_0(a_0))` | Yes | `assignment.log_weight` (epoch 1), with active set = surviving+birth entities from epoch 0 |
| Epoch-1 observation likelihood | Yes | detector/geometry/clutter/miss terms (epoch 1) |
| Birth transitions | Yes | births create `b0_*` entities with `birth_existence_log_probability` and birth-state UKF update |
| Death transitions | Yes (survival = 1 in test model, log 0) | survival log added; for `survival_probability < 1` the same `_propagate` log applies |
| Proposition factors | Not in the small-case test model (no factors) | P3 evaluation uses `_evaluate_one_assignment` which excludes factors; factor marginals must be added per epoch in production, exactly as the current filter adds them after assignment |
| Continuous-state integration | Sampled, not integrated | UKF states are carried per hypothesis (`states_history`); the proposal samples discrete assignments and propagates continuous states deterministically given the assignment, so no integration correction is needed; the weight remains `log Z` |
| Partition function `Z_{0:1}` | Yes | `_logsumexp` over all enumerated `(a_0,a_1)` pairs |
| Importance-weight increment | Yes | `log w = log Z_{0:1}`, `k_actual = 1` |

**Continuous states:** they are not integrated out; they are deterministically propagated (UKF predict/update) conditional on the discrete assignment. No additional Jacobian or integration weight is required because the continuous proposal is a delta at the UKF-updated state, matching the production filter's `q_x = p(x|...)` cancellation.

### 3.2 Enumeration bound check

The block assignment space is the Cartesian product of per-epoch structurally allowed assignments, but epoch-1's active entity set depends on epoch-0 births. For G4 sizes (`m ≤ 2` detections, `n ≤ 2` initial entities, births ≤ `m`):

- Epoch-0 structural count: at most `count_formula(2,2) = 14`.
- Epoch-1 structural count (active up to 4 entities): at most `count_formula(2,4) = 32`.
- Product: at most **448**, not 196.

The design report's bound of 196 (`14²`) is **not valid** after epoch-0 births enlarge the epoch-1 entity set. The correct worst-case bound for G4 sizes is **≤ 448** (and higher if `m=4,n=3` T=1 cases are considered; those are single-epoch and capped separately). The enumeration cap (256) can bind for the product in rare high-detection cases; `result.complete` must be checked.

### 3.3 P3 prototype results (analysis-only, no production changes)

Implemented in `scratch/p3_prototype.py`: enumerates joint `(a_0,a_1)`, samples `N` particles i.i.d. from the normalized posterior, weight `1/N` (equivalent to `log Z_{0:1}` per particle), then computes the same metrics as the G4 harness.

| Metric | P3 (N=512, 30 cases) | Production baseline P0 (N=512, 30 paired cases) | Official G4 T=2 |
|---|---|---|---|
| per-det KL median | **0.00520** | 0.06043 | 0.10068 |
| per-det KL p95 | 0.08212 | 0.88154 | 0.92842 |
| assign KL median | **0.09438** | 0.17613 | — |
| assignment-history coverage | **0.382** | — | 0.3132 (mean) |
| missing births | 9 / 30 (0.30/case) | support_floor 10 / 30 | 386 total |
| entity coverage | 0.903 | — | 0.8698 (mean) |
| cont error median | 0.05176 | 0.05215 | — |
| partition-function error `|log Z - log Z_exact|` | max 1.52×10⁻¹¹ | — | — |

**Unbiasedness verification:** `log Z_{0:1}` agrees with `exact.log_partition` to ≤ 1.5×10⁻¹¹ on 100 cases. The empirical assignment distribution is closer to the exact posterior than the production filter on the same case distribution (assign KL median 0.094 vs 0.176; per-det KL median 0.0052 vs 0.060). Residual error is consistent with finite Monte Carlo sampling (N=512) and remaining missing births.

**Runtime:** 30 cases in 11.2 s (≈0.37 s/case); 100 cases in 14.0 s wall (≈0.14 s/case with parallel BLAS).  
**Peak RSS:** ≈0.65 GB, dominated by the Python/SciPy/NumPy runtime footprint; per-case incremental allocation is small. The 256 MiB working-memory bound is **not** independently verified by this prototype (the measurement includes the interpreter).

**P3 decision criteria:**

1. Mathematical proposal correct: **Yes** (factor audit above; Z matches exact).
2. All target factors accounted for: **Yes** for deaths/births/assignment/observation; factors must be added per epoch in production (not exercised in the no-factor test model).
3. Partition function agrees with exact reference: **Yes** (≤1.5×10⁻¹¹).
4. Posterior sampling agrees within Monte Carlo error: **Yes** (improvement over baseline; residual error consistent with N=512).
5. No unexplained structural support violations: **Improved** (missing births 0.30 vs 0.33/case; not eliminated).
6. Computation feasible: **Yes** (≤448 combos/case, <1 s/case).

**P3 may advance** to an authorized engineering implementation, with the enumeration-cap correction (use 512 cap and check `result.complete`) and the factor-per-epoch addition.

---

## 4. P4 — unbiased birth-support maintenance: mathematical verdict

### 4.1 Fresh derivation

Let `π_h` be the posterior mass of birth-history `h` in the pre-resample set (`∑_h π_h = 1`). Let the modified selection distribution be

```
tildeπ_h = max(π_h, ε_h) / Z_tilde,   Z_tilde = ∑_h max(π_h, ε_h).
```

Resample `N` particles from `tildeπ` and assign each selected particle of history `h` the corrected weight

```
w'_h = (π_h / tildeπ_h) * (1 / N_sel,h)   [per-history total form]
```

or, equivalently, `π_h / tildeπ_h` per particle. Taking expectation over the selection:

```
E[ (1/N) ∑_{selected} (π_h/tildeπ_h) f_h ] = ∑_h tildeπ_h (π_h/tildeπ_h) f_h = ∑_h π_h f_h .
```

So the corrected weights are **unbiased in expectation** for any `ε_h > 0`, including histories with `π_h = 0`? No: if `π_h = 0`, then `π_h/tildeπ_h = 0`, so the corrected weight is zero. More importantly:

### 4.2 Can P4 create a history absent from the pre-resample population?

**No.** Resampling selects a multiset of indices from the *existing* particles. If no particle carries history `h`, then `π_h = 0` and there is no index to select; the modified distribution cannot produce `h`. The floor `ε_h` only redistributes mass among *existing* histories; it cannot invent a history. This was verified numerically: an absent history remains absent under any resampling scheme (`scratch/p4_check.py`).

**Therefore P4 alone cannot address the root cause.** It is a support-*preservation* tool, not a support-*creation* tool. It is mandatory *with* P3 (which can sample the missing birth at epoch 1 from the joint posterior) or with a birth-injection proposal (Remedy C). The design report's framing of D as "guarantees minimum support" is correct only for histories already present.

### 4.3 Additional correction required

To create a birth history absent from all particles, a proposal that can generate it is required:

- **P3 (preferred):** joint two-epoch sampling re-opens `a_0` at epoch 1, so a missed birth can be sampled from the joint posterior with correct weight.
- **Remedy C (fallback):** birth injection `q_mix = (1-α)q_a + α∑_b π_b δ_{a_b}` with weight correction; guarantees support but higher variance and requires tracking `π_b`.

### 4.4 Systematic-resampling caveat for P4

Because production uses systematic resampling, the inclusion probability of a fragmented history can be below `min(1,Nπ_h)` (§2.2). P4's floor must be applied to the *particle-level* selection probabilities, and the corrected weights must be normalized over the selected set. Finite-sample self-normalization bias is small (numerical check: bias ≈ 0.004 on 2000 trials) but present; monitor ESS.

---

## 5. P2 — full-lag MH proposal support verdict

### 5.1 Inspection of `mh_step` and move types

`feasible_moves` (in `rhan_atlas/inference/mh.py`) generates:

- **Reassignments:** for each detection, candidate destinations `E` (any unused active entity), `B`, `C`. So a detection can be moved to a birth.
- **Swaps:** exchange destinations of two entity-assigned detections.

The proposal kernel *can* propose a discrete assignment containing a birth that was absent from the particle's original assignment, because `B` is always a candidate.

### 5.2 Why this does not create a valid birth history

`_rejuvenate_current` (in `rhan_atlas/belief/filter.py`) writes back only `destinations` into `EpochDiscrete`; it does **not** update the particle's `existence`, `continuous`, or `categorical` state for the new assignment. A move from `E` to `B` changes the discrete label but leaves the particle without the birth's continuous state (and keeps the original entity's state). The target (`_current_epoch_target` / `_lag_target`) evaluates the log-joint from predicted states but the accepted particle's state is inconsistent with the new discrete history. Therefore full-lag MH can relabel discrete histories but **cannot create a physically consistent birth history** absent from the population.

### 5.3 Target completeness

The full-lag target `_lag_target`:

- Omits death-transition logs (`died=[]`, survival log from record).
- Omits proposition-factor marginals.
- Recomputes states forward from predicted states (correct but expensive).

AI-018 reconciliation (§4 of the design report) requires completing `_lag_target` with deaths and factors while keeping checkpoints forward-filtering and causal. Even after completion, MH remains a **diversity rejuvenation** tool, not a support-creation tool, because it cannot introduce a history absent from all particles.

### 5.4 Verdict

- Can full-lag MH propose assignment histories absent from the current population at the discrete level? **Yes** (B/C candidates exist).
- Can it create a *valid, state-consistent* birth history absent from the population? **No** (state not updated on accept; target incomplete).
- Detailed balance: holds for the MH kernel for any target that is a function of `LagState` (proven by `test_mh_transition_matrix_satisfies_detailed_balance`), but the current target is the *wrong* distribution (missing deaths/factors).
- Recommendation: complete the target per AI-018, enable only as diversity rejuvenation inside the retained lag, never as the primary birth-recovery mechanism.

---

## 6. Remaining risks

1. P3 still exhibits finite-sampling misses (0.30 births/case); P4 or injection is required to guarantee support. P3 alone does not close the gap.
2. The enumeration bound is 448, not 196; the cap must be raised to 512 and `result.complete` checked in production.
3. Continuous marginals improve (median 0.052) but p95 = 1.0 when a birth is missing; P3+P4 needed.
4. The 256 MiB working-memory bound is not verified; measured peak RSS ≈0.65 GB includes the interpreter.
5. T=1 enumeration tail (m=4,n=3, 304 structural assignments vs cap 256) remains a separate issue; P1 handles it.
6. No full G4 run has been executed; no gate claim is made.
7. Full-lag MH target completion code is not implemented.

---

## 7. Recommendation: smallest valid correction

Implement, in this order and only under explicit authorization:

1. **P3 (primary):** joint two-epoch block assignment sampling for T=2, using `q_{a_{0:1}}` with `log w = log Z_{0:1}`, enumeration cap raised to 512 with `result.complete` checked, factors applied per epoch.
2. **P4 (mandatory secondary):** unbiased birth-support maintenance at epoch-1 resampling using `tildeπ = max(π,ε)` with corrected weights `π/tildeπ`, to preserve high-mass births that P3 samples.
3. **P2 target completion (tertiary):** complete `_lag_target` with death-transition logs and proposition-factor marginals; enable full-lag MH as diversity rejuvenation only.
4. **P1 (config):** raise `assignment_cap` to 512 for T=1 high-detection cases.

Do not implement P4 alone (cannot create absent histories), do not increase the particle budget or relax thresholds, and do not run a full G4 gate until the controlled ablation (100 cases, then 1000 T=2) passes unbiasedness and support checks.

**G4 remains FAIL.** No production change is made by this document. No Git commit. No Wave 4, no G5/R4f-C1 access, no historical artifact modification.