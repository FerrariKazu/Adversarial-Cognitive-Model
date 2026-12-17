# G4 — Birth-History Recovery and Particle Diversity: Design Report

**Date:** 2026-12-04  
**Status:** G4 remains **FAIL**. This document is a design and controlled-validation specification only. No production algorithm, threshold, particle budget, checkpoint semantics, or gate verdict is changed by this document.  
**Primary forensic reference:** `G4_T2_PARTICLE_HISTORY_FORENSIC_REPORT.md`  
**Preserved contract:** ADR-017 Option A posterior proposal (`q_a = p(a|T)p(z|a)/Z`, `log w = log Z`, `k_actual = 1`), 512 particles, all original thresholds (V-01 median per-det KL < 0.01; proposed p95 < 0.05, p99 < 0.10), frozen case seeds (20260426 / 20260427, offset 0), frozen manifests, historical G4 artifacts.

---

## 1. Failure chronology

The T=2 failure is a sequential importance-sampling support problem. The chronology below is resolved from the production path in `rhan_atlas/belief/filter.py` (`step`, `_apply_assignment`, resampling block, `_rejuvenate_current`) and the exact reference in `rhan_atlas/verification/flrbpf_reference.py`. Stages 1–7 correspond to the seven required observation points.

| Stage | Production event | What survives | Birth-history consequence |
|---|---|---|---|
| 1 | Birth assignments proposed at epoch 0 | `enumerate_assignments` includes `B` choices in `_apply_assignment`; `q_a` posterior includes births | Every birth with positive mass is *proposed*; proposal support is not the issue |
| 2 | Birth assignments actually sampled | `rng["assignment"].choice(..., p=probabilities)` selects one assignment per particle | A birth survives into a particle only if that particle’s draw is a birth assignment; with 512 particles many high-mass births receive zero samples |
| 3 | Birth histories present after weighting | `normalize_log_weights`; `weighted` particles retain all sampled histories; weights `log w = log Z` | No history is removed by weighting; weight accounting verified to 2.84e-14 |
| 4 | Birth histories present immediately before resampling | `weighted` list is the pre-resample set | Same as stage 3; resampling trigger (`ESS < 0.5 N`) only decides whether to resample, it does not delete histories yet |
| 5 | Birth histories surviving resampling | `systematic_resample` selects indices; particles are copied verbatim including `discrete_history` | Histories not selected disappear permanently; forced resampling changes selection but not support (paired 50 T=2 cases: 0 missing-entity improvements) |
| 6 | Birth histories after current-epoch MH | `_rejuvenate_current` with `use_full_lag = False` reassigns only epoch-1 destinations | Cannot reintroduce an epoch-0 birth; `born` tuple for epoch 0 is immutable in the moved particle; continuous state for a missing birth is never created |
| 7 | Birth histories available before epoch-1 processing | `self.particles` after step; `self.history[epoch]` stored | Only surviving histories remain; epoch-1 processing conditions on this reduced support |

### Classification of every missing birth

For a T=2 case with a missing birth entity `b0_*` in the final marginal, the forensic classification is:

1. **Never proposed** — ruled out for the birth choices in scope: `enumerate_assignments` emits `B` for every detection when `birth_allowed` is true, and the posterior proposal includes them. (Enumeration truncation is a separate, moderate cause for large T=1 cases, not for T=2 births.)
2. **Proposed but never sampled** — **dominant**. A birth assignment can have high mass in epoch 0 yet receive zero of 512 particles because sampling is per-particle and independent; the probability of absence is `(1 - p)^512`, which for small `p` is non-negligible.
3. **Sampled but lost during weighting/resampling** — possible but not the dominant mode. Weighting does not delete particles; resampling (stage 5) can drop a sampled birth if its particle’s joint two-epoch weight is low. Paired forced-resampling shows missing-entity counts unchanged, indicating the loss is already determined before the resampling trigger.
4. **Present after resampling but subsequently lost** — ruled out by design: MH (stage 6) does not remove entities; it only reassigns the current epoch. A birth present in a surviving particle remains in that particle’s `discrete_history[0].born`.

**Conclusion of chronology:** the loss occurs at the intersection of stage 2 (independent per-particle sampling of a multiplicatively growing history space) and stage 5 (resampling that copies histories verbatim). Weighting, MH, and checkpointing are not the deletion points. This matches the forensic finding that assignment-history coverage is 0.4595 at T=1 and 0.3132 at T=2.

---

## 2. Root-cause determination

Ranked by evidence strength (carried over and sharpened from the forensic report):

1. **Birth-history loss during resampling / sampling (strong).** All 386 missing entities in the ordinary run are epoch-0 births (`b0_*`); zero initial entities missing; entity coverage 1.0 at T=1 and 0.8698 at T=2; forced resampling recovers none. The mechanism is support loss, not weight degeneracy.
2. **MH rejuvenation is current-epoch only by construction (strong).** `_rejuvenate_current` sets `use_full_lag = False`; the full-lag target `_lag_target` is disabled because it lacks death transitions and proposition factors and is too expensive. Current-epoch MH cannot reintroduce a lost birth history.
3. **Combinatorial history space vs. 512 particles (moderate).** Assignment-history coverage 0.3132 at T=2; unique-history counts are small relative to 512. Fundamental SMC limitation under the frozen budget.
4. **Structural proposal-support violations (moderate).** 63 T=2 cases where absence is statistically implausible under a supporting proposal (median KL 0.8046). Evidence of systematic exclusion beyond finite sampling.
5. **Enumeration tail truncation for large T=1 cases (moderate, separate).** `m=4, n=3` gives 304 structurally allowed assignments vs. cap 256. Contributes to 3 T=1 structural violations; not the cause of T=2 birth loss.
6. **ESS degeneracy (strong, correlational).** `r(ESS, per-det KL) = -0.816`. ESS measures weight concentration, not history coverage; high ESS does not imply birth support.

**Root cause in one sentence:** the filter performs locally optimal per-epoch assignment sampling followed by verbatim resampling, so a high-mass epoch-0 birth history can be absent from all 512 particles before epoch 1 begins, and no subsequent step can recreate it.

---

## 3. Mathematical derivations

Notation: `a_t` is the full assignment at epoch `t` (destinations for all detections), `x_t` is the continuous/categorical state, `z_t` the observation, `T_t` the transition/survival model. The exact finite-horizon posterior for `T=2` is

\[
p(a_0, a_1, x_1 \mid z_0, z_1, x_{-1})
\propto
p(a_0 \mid x_{-1})\, p(z_0 \mid a_0, x_{-1})\,
p(a_1 \mid x_0(a_0))\, p(z_1 \mid a_1, x_0(a_0))\,
p(x_1 \mid a_0, a_1, x_{-1}),
\]

where `x_0(a_0)` is the state after applying `a_0` (including births `b0_*`).

### 3.1 Current production update (ADR-017 Option A)

For one particle carrying history `a_0` and state `x_0`:

\[
q_a(a_1 \mid x_0, z_1) = \frac{p(a_1 \mid x_0)\, p(z_1 \mid a_1, x_0)}{Z_1},
\qquad
\log w_1 = \log Z_1,
\qquad
k_{\text{actual}} = 1.
\]

The epoch-0 assignment is **not** in the support of this update: it is fixed by the particle’s `discrete_history[0]`. Therefore the marginal posterior over `a_0` is approximated by the empirical distribution of the retained particles after epoch-0 resampling, which is the point of support loss. The current-epoch MH target `_current_epoch_target` re-evaluates only `a_1` and cannot change `a_0`.

### 3.2 Why verbatim resampling loses births

Resampling selects a multiset of indices `I` of size `N=512` from the weighted particles with probability proportional to `w_i`. A birth history `h` (the set of particles whose `discrete_history[0]` contains birth `b`) survives iff at least one selected index is in `h`. If `h` has total mass `π_h` and is represented by `k_h` particles, the survival probability is

\[
P(\text{survive}) = 1 - (1 - \hat\pi_h)^N \approx 1 - (1-\pi_h)^N,
\]

which for small `π_h` can be far below 1. Forced resampling does not change this: it re-runs the same selection with a different uniform draw, so a history absent from the pre-resample set cannot appear.

### 3.3 Remedy B — joint two-epoch block assignment sampling

Instead of fixing `a_0` from the particle and sampling only `a_1`, sample the **joint** assignment `(a_0, a_1)` for each prior particle (which encodes `x_{-1}`, the initial state) from the two-epoch posterior:

\[
q_{a_{0:1}}(a_0, a_1 \mid x_{-1}, z_0, z_1)
=
\frac{p(a_0 \mid x_{-1})\, p(z_0 \mid a_0, x_{-1})\,
      p(a_1 \mid x_0(a_0))\, p(z_1 \mid a_1, x_0(a_0))}{Z_{0:1}},
\]

with weight

\[
\log w_{0:1} = \log Z_{0:1}
=
\log \sum_{a_0, a_1}
p(a_0 \mid x_{-1})\, p(z_0 \mid a_0, x_{-1})\,
p(a_1 \mid x_0(a_0))\, p(z_1 \mid a_1, x_0(a_0)).
\]

**Unbiasedness:** this is importance sampling with a locally optimal (posterior) proposal over the joint assignment; the weight is the exact marginal likelihood of the two-epoch block given `x_{-1}`. The estimator of any function of `(a_0, a_1, x_1)` is unbiased because `E[w \cdot f] = Z \cdot E_{posterior}[f]`. Deaths, survival, and proposition factors enter through `p(z_t \mid a_t, x_{t-1})` and the state transition `p(x_1 \mid a_0, a_1, x_{-1})` (including birth states and survival logs), exactly as in the single-epoch `_evaluate_one_assignment`. The block assignment space is the Cartesian product of per-epoch structurally allowed assignments; for the G4 sizes (`m ≤ 2`, `n ≤ 2`) this is at most ~14² = 196, which is enumerable. For T=1, the single-epoch proposal is unchanged.

**Key property:** because `a_0` is resampled at epoch 1 jointly with `a_1`, a birth that was missed at epoch 0 can be reintroduced at epoch 1 with correct weight, as long as its mass is in the joint posterior. This directly addresses failure mode (2) and (3).

### 3.4 Remedy A — full-lag resample-move MH (target completion)

MH over the retained lag window targets the smoothing posterior

\[
\pi(a_{t-L+1:t} \mid z_{0:t}, x_{t-L})
\propto
\prod_{s=t-L+1}^{t}
p(a_s \mid x_{s-1}(a_{<s}))\, p(z_s \mid a_s, x_{s-1}(a_{<s}))\,
p(x_s \mid a_s, x_{s-1}),
\]

including survival/death logs and proposition-factor marginals. The current `_lag_target` evaluates the product of per-epoch log-joints but **omits** (i) death-transition logs (it uses `survival_log = record.base_existence_log` with `died=[]`, i.e. assumes survival), and (ii) proposition-factor marginals (it does not call the factor update). It also recomputes states forward from `predicted_states`, which is correct but expensive.

**Detailed balance:** the MH kernel in `mh.py` satisfies detailed balance for any target that is a function of the `LagState` (proven by `test_mh_transition_matrix_satisfies_detailed_balance`), provided the proposal distribution is symmetric in the sense that `q(x'|x)/q(x|x')` is computed exactly. The production `mh_step` computes `forward` and `reverse` proposal probabilities over the full grouped move set, so detailed balance holds for the completed target. The gap is the target, not the kernel.

**Limitation:** MH can only move among assignments already in the support of the retained particles’ discrete states; it cannot create a birth history that is absent from all particles. It is a diversity recovery tool, not a support creation tool. It is therefore complementary to B, not a substitute.

### 3.5 Remedy D — unbiased birth-support maintenance at resampling

Let `π_h` be the posterior mass of birth-history `h` (sum of particle weights whose epoch-0 history contains `h`), and let `ε_h > 0` be a minimum mass floor for high-mass birth histories (e.g. those with `π_h > 1/N`). Define a modified selection distribution

\[
\tilde\pi_h = \max(\pi_h, \epsilon_h), \quad \tilde\pi = \tilde\pi / \sum_h \tilde\pi_h.
\]

Resample from `tildeπ` instead of `π`, and assign each selected particle a **corrected weight**

\[
w'_h = \frac{\pi_h}{\tilde\pi_h} \cdot \frac{1}{N_{\text{sel},h}}
\]

(or equivalently keep particles unweighted with a multiplicity correction) so that `E[w' \cdot f] = E_\pi[f]`. This is standard importance resampling with a biased proposal and exact correction. It guarantees that every birth history with `π_h > 0` and `ε_h > 0` receives at least one particle, at the cost of increased variance for the corrected weights. A forced minimum allocation **without** this correction (the rejected alternative) is biased because it changes the target distribution.

### 3.6 Remedy E — history-stratified resampling

Stratify particles by their canonical `discrete_history` key and apply systematic resampling within each stratum with allocation proportional to stratum mass. Unbiasedness holds iff the within-stratum selection is unbiased and the stratum allocations sum to `N` with probabilities proportional to stratum weights. To guarantee a minimum count per stratum, combine with the correction in 3.5 (treat each stratum as a history). Without correction, guaranteeing minimum counts changes the target and is biased.

### 3.7 Remedy F — auxiliary particle filter

Pre-weight particles by an approximation of the predictive likelihood of the *next* observation before sampling, then correct. For the production filter, the proposal is already locally optimal per epoch (`q_a = posterior`), so the auxiliary weight is proportional to `Z_1` predicted from the propagated state. APF can reduce ESS degeneracy but does not create birth support and adds a predictive-likelihood approximation. It is a candidate for ESS improvement (correlate 3), not for the root cause.

### 3.8 Remedy C — history-aware assignment proposals (birth injection)

Mix the optimal proposal with a birth-injection component:

\[
q_{\text{mix}}(a) = (1-\alpha)\, q_a(a) + \alpha \sum_{\text{births } b} \pi_b \, \delta_{a_b}(a),
\]

where `a_b` is an assignment containing birth `b` and `π_b` its posterior mass. Weight correction divides by `q_mix` instead of `q_a`. Unbiased iff `q_mix` has support wherever the posterior does (`α < 1` and every positive-mass assignment remains reachable). This guarantees birth support but increases variance and requires tracking `π_b` across particles. It is more complex than B and is retained as a fallback.

---

## 4. AI-018 dependency resolution

AI-018 (checkpoint/MH-target semantics) must be reconciled before full-lag MH is enabled. The smallest mathematically consistent design is:

| Concept | Current (interim) semantics | Required for full-lag MH | Smallest consistent resolution |
|---|---|---|---|
| Checkpoint at `τ` | Forward-filtering posterior after evidence through `τ`; drops retained lag; stores particles only | Must remain forward-filtering so resume is exact | **Keep checkpoint semantics unchanged.** Do not silently convert to smoothed state. |
| Forward-filtering posterior | `p(x_τ, a_0:τ \| z_0:τ)` represented by particles | Same | No change |
| Lag-window smoothing posterior | `smooth_lag` reweights retained history using future evidence; does not alter particles | MH target must be consistent with the same conditioning set | MH target conditions on observations through the *current* epoch only (causal filtering), not on future observations; smoothing remains a separate post-hoc reweighting |
| Rejuvenation target | Current-epoch only | Joint over retained lag | Complete `_lag_target` to include deaths + factors, but keep conditioning on `z_0:t` (causal), not smoothed |
| Death transitions | Omitted (`died=[]`, survival log from record) | Include per-epoch survival/death logs and state removal | Add death log terms to `_lag_target`; reject assignments that reference dead entities (already done via state propagation) |
| Proposition factors | Omitted | Include factor marginals and categorical updates | Apply factor update per epoch inside `_lag_target`, matching `_apply_assignment` |

**Smallest consistent design:** keep checkpoints forward-filtering and causal; complete `_lag_target` by adding (i) death-transition logs and (ii) proposition-factor marginals; gate full-lag MH behind a config flag; do not change checkpoint format or resume semantics. This is a target-completion task, not a semantics change.

---

## 5. Controlled prototypes

Prototypes are to be run as analysis-only scripts (no production changes) on small, independently enumerated cases, with paired deterministic seeds. Required prototype set:

| Prototype | What it changes | Baseline comparison | Key risk |
|---|---|---|---|
| P0 | Frozen baseline (current) | — | — |
| P1 | `assignment_cap` 256 → 512 (T=1 tail) | P0 | Cost; may not change medians |
| P2 | Full-lag MH target completed (deaths + factors) | P0 on 100 T=2 cases | Mixing/cost; cannot create absent histories |
| P3 | Joint two-epoch block sampling (Remedy B) | P0 on 100 T=2 cases | Enumeration cost; must verify unbiasedness |
| P4 | Unbiased birth-support maintenance (Remedy D) | P0 on 100 T=2 cases | Variance inflation; correction correctness |
| P5 | P3 + P4 combined | P0 | Interaction effects |

Each prototype must report: per-det KL (median, p95, p99), full-assignment KL, missing births, entity coverage, assignment-history coverage, structural violations, ESS, unique-history counts, posterior bias (vs. exact reference), detailed balance where applicable, runtime and memory.

**Adversarial cases required:** multi-birth (n=2, m=2 with births in both epochs), multi-detection (m=2), and cases where a birth is high-mass but requires a specific prior history (the failure mode in §1).

**Unbiasedness verification:** for P3, compare the empirical assignment distribution of the filter against the exact reference on ≥ 50 small cases; KL must be statistically indistinguishable from P0’s finite-sampling floor. For P4, verify the corrected weights sum to the exact partition function on small cases.

---

## 6. Candidate algorithm evaluation

| Candidate | Addresses root cause? | Preserves posterior? | Exact-reference fit | Death/factor support | Cost | Verdict |
|---|---|---|---|---|---|---|
| A Full-lag MH (completed) | Diversity only; cannot create absent histories | Yes, if target completed | Medium | Must be completed (§4) | Medium-high | **Complement**, not primary |
| B Joint two-epoch block sampling | Yes — resamples `a_0` at epoch 1 | Yes (locally optimal proposal, weight = `log Z_{0:1}`) | High (enumeration matches exact reference) | Yes (via `_evaluate_one_assignment`) | Medium (≤ 196 combos) | **Primary** |
| C History-aware proposals / birth injection | Yes (guarantees birth support) | Yes with weight correction | Medium | Yes | Medium | Fallback |
| D Unbiased birth-support maintenance | Yes (guarantees minimum support) | Yes with correction `π/tildeπ` | Medium | N/A (resampling) | Low-medium | **Secondary, mandatory with B** |
| E History-stratified resampling | Diversity | Yes if unbiased; biased if minimum counts forced | Medium | N/A | Low-medium | Use D’s correction |
| F Auxiliary particle filter | ESS only | Yes with correction | Low | N/A | Medium | Optional ESS aid |
| Roughening | None relevant | No (variance inflation) | None | No | Low | Reject |

**Selection per §6 criteria of the assignment:**

1. Addresses birth-history failure: B and D (primary), C (fallback), A (diversity only).
2. Preserves target posterior or justified approximation: B and D preserve exactly; A preserves if target completed; C preserves with correction.
3. Passes independent exact-reference comparisons: B is the closest to the exact reference by construction (same enumeration, two-epoch block).
4. Preserves birth/death semantics: B and D (B evaluates survival/death logs).
5. Avoids silently discarding contradictory hypotheses: D’s correction keeps low-weight births with corrected weights instead of dropping them.
6. Acceptable cost: B’s enumeration is ≤ 196 for G4 sizes; D is O(N) with a sort.
7. Improves failure metrics without moving error: B targets the exact failure (birth loss); D prevents support collapse; neither changes continuous-state error.

**Recommendation:** Implement **B (joint two-epoch block sampling) as the primary correction**, combined with **D (unbiased birth-support maintenance)** at epoch-1 resampling, and **complete A (full-lag MH target)** as a diversity rejuvenation step within the retained lag. Raise the enumeration cap for T=1 high-detection cases (P1). Do not implement F or roughening as primary remedies. Do not change the particle budget, thresholds, or ADR-017 Option A contract.

---

## 7. Bias analysis

| Source of potential bias | Analysis | Mitigation |
|---|---|---|
| Dropping `a_0` from the update (current) | Biases marginal over `a_0` toward sampled histories; the documented failure | B removes this by joint sampling |
| Forced minimum allocation without correction | Changes target distribution; biases mass toward low-weight histories | D’s `π/tildeπ` correction keeps expectation exact |
| Block sampling with truncated enumeration | If `assignment_cap` binds, high-mass assignments may be omitted; biases `Z` | Keep cap ≥ structural count (raise to 512 for safety); verify `result.complete` |
| MH with incomplete target (current) | Target does not match posterior; detailed balance holds for the wrong distribution | Complete target per §4 before enabling |
| APF predictive approximation | If predictive likelihood is poor, variance increases but expectation remains correct | Keep correction weight; treat as optional |
| Particle depletion after correction | Corrected weights may be extreme | Monitor ESS; fall back to standard resampling if ESS collapses |

**Posterior bias metric:** for each prototype, compute the KL between the filter’s empirical assignment distribution and the exact reference’s assignment distribution on small cases. A valid remedy must not increase this KL relative to the finite-sampling floor; B should reduce it by recovering birth support.

---

## 8. Performance comparisons

| Configuration | Expected runtime | Memory | Notes |
|---|---|---|---|
| Baseline P0 | ~3524 s / 2000 cases | ~2 MB report | Reference |
| P1 (cap 512) | +5–10% | +small | T=1 only |
| P2 (full-lag MH) | +30–60% | +small | MH sweeps × particles × lag |
| P3 (block sampling) | +40–80% on T=2 | +small | Enumeration 14→196 per particle |
| P4 (support maintenance) | +<5% | +small | O(N) correction |
| P3+P4 | +45–85% on T=2 | +small | Combined |

Full three-variant ablation (A, B, C) plus baseline: ~4 × 3524 s ≈ 3.9 h (per forensic §14). Block-sampling ablation on 100 T=2 cases first (~100–200 s) before committing to 1000.

---

## 9. Recommended correction

**Primary:** Implement joint two-epoch block assignment sampling (Remedy B) for T=2, using the two-epoch posterior `q_{a_{0:1}}` with weight `log Z_{0:1}` as derived in §3.3. This is the smallest change that lets the filter resample epoch-0 births at epoch 1 with correct weights, directly addressing the demonstrated root cause.

**Secondary (mandatory):** Add unbiased birth-support maintenance (Remedy D) at epoch-1 resampling using the corrected selection distribution `tildeπ = max(π, ε)` with weight correction `π/tildeπ`. This prevents the 386 missing-entity cases without changing the target.

**Tertiary:** Complete the full-lag MH target (Remedy A) per §4 and enable it as a diversity rejuvenation step within the retained lag. This improves diversity but cannot create absent histories; it is complementary.

**Low-risk config:** Raise `assignment_cap` from 256 to 512 for T=1 high-detection cases (m=4, n=3, 304 structural assignments).

**Explicitly not recommended:** roughening (no history effect), forced minimum allocation without correction (biased), APF as primary (marginal gain), particle-budget increase (frozen), threshold relaxation (frozen).

**No production change is made by this document.** The implementation is deferred to a separate, explicitly authorized engineering step.

---

## 10. Remaining uncertainties

1. Whether block sampling’s enumeration cost (≤ 196) is acceptable under the 256 MiB working-memory bound has not been measured.
2. Whether the corrected weights in D cause ESS collapse on adversarial cases is untested.
3. Whether full-lag MH, once completed, mixes well enough to improve diversity is projected, not demonstrated.
4. AI-018 is reconciled in design (§4) but the target completion code is not yet implemented.
5. No continuous finite-horizon exact reference exists; continuous quantities remain partially validated.
6. The forced-resampling diagnostic is small (100/50) and cannot support population conclusions.
7. Whether block sampling reduces T=2 median KL below 0.01 is a hypothesis to be tested, not a claim.

---

## 11. Proposed full G4 validation protocol

Run under the frozen contract (same seeds 20260426 / 20260427, offset 0, 512 particles, ADR-017 Option A):

1. **Baseline** (current frozen config): 1000 T=1 + 1000 T=2.
2. **P1** (cap 512): 1000 T=1 only.
3. **P3** (block sampling): 100 T=2 first, then 1000 T=2 if unbiasedness holds.
4. **P4** (support maintenance): 100 T=2 first, then 1000 T=2.
5. **P3+P4**: 1000 T=2.
6. **P2** (full-lag MH completed): 100 T=2 subset.
7. Combined (P1 + P3 + P4 + P2) if individually beneficial: 1000 T=1 + 1000 T=2.

**Metrics per run:** per-det KL (median, p95, p99), full-assignment KL, cont error, missing births, entity coverage, assignment-history coverage, structural violations, ESS distribution, unique-history counts, posterior bias vs. exact reference, runtime, memory.

**Gate claim:** none until the full protocol completes and owner review. G4 remains FAIL until then. No Wave 4, no G5/R4f-C1 access, no historical artifact modification, no Git commits.

---

**Final statement: G4 remains FAIL.** This document specifies a mathematically grounded correction path (joint two-epoch block sampling with unbiased birth-support maintenance, plus completed full-lag MH rejuvenation) without implementing it, changing thresholds, or changing the particle budget.