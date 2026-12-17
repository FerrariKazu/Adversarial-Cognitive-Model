# G4-T2 — Particle History Support and Degeneracy: Forensic Report

**Date:** 2026-12-04
**Status:** G4 remains **FAIL**. No production code, thresholds, particle budget, or gate verdict changed.
**Source evidence:** ordinary G4 run (`g4_flrbpf_kl_report.json`, 1000 T=1 + 1000 T=2, 512 particles, ADR-017 Option A posterior proposal) and forced-resampling diagnostic (`g4_flrbpf_forced_resample_report.json`, 100 T=1 + 50 T=2). Supplementary instrumented replays (120 T=1, 80 T=2 with ESS/unique-history capture; 250 T=2 with missing-entity/structural capture) were run for analysis only and are not gate results.

---

## 1. Failure decomposition

Frozen G4 outcome (ordinary run):

| Horizon | n | per-det KL median | p95 | p99 | missing entities | entity coverage | assignment-history coverage |
|---|---|---|---|---|---|---|---|
| T=1 | 1000 | 0.00906 | 0.08518 | 0.13743 | 0 | 1.0000 | 0.4595 |
| T=2 | 1000 | 0.10068 | 0.92842 | 1.26717 | 386 | 0.8698 | 0.3132 |

Support accounting (ordinary run):

| Horizon | raw support failures | above-floor omissions | structural proposal-support violations |
|---|---|---|---|
| T=1 | 1883 | 159 | 3 |
| T=2 | 2002 | 381 | 63 |

Expected finite-sample coverage (reported by harness): T=1 0.9696, T=2 0.9658.

Interpretation of the dominant failure:

- T=1 passes the median per-detection KL threshold (0.00906 < 0.01) but fails the proposed tail thresholds (p95 0.085 > 0.05, p99 0.137 > 0.10).
- T=2 fails by an order of magnitude on the median (0.10068 vs 0.01) and has a heavy tail.
- Entity coverage is perfect at T=1 and degrades to 0.8698 at T=2, with 386 missing-entity cases.
- All 386 missing entities in the ordinary run are birth entities created at epoch 0 (`b0_*`); no initial entity (`e*`) is ever missing (verified on a 250-case T=2 replay: 98/98 missing were `b0_*`, 0 initial).
- Assignment-history coverage is low and falls from 0.4595 (T=1) to 0.3132 (T=2), consistent with combinatorial growth of two-epoch assignment histories.

Conclusion of decomposition: the T=2 failure is dominated by loss of birth-assignment histories across the epoch-1 resampling step, not by continuous-state (UKF) error or by weight accounting (verified to 2.84e-14).

---

## 2. Per-case analysis

### 2.1 What the per-case fields show

Each official case records per-detection KL (max over detections/epochs), full-assignment KL, continuous error, support counters, missing entities, entity coverage, assignment-history coverage, and expected finite-sample coverage.

Observations from the 1000-case ordinary run:

- `per_det_kl` and `assign_kl` move together (instrumented T=2 correlation r = 0.399), so the per-detection marginal error is largely a symptom of full-assignment history error.
- `cont_error` is essentially uncorrelated with `per_det_kl` in T=2 (r = 0.016 in a 250-case replay of the official metric; r = -0.018 in the 80-case instrumented run). Continuous-state (UKF) error is therefore not the driver of the KL failure; the driver is discrete assignment support.
- `tv` (max total-variation over detection marginals) is strongly correlated with per-det KL in T=2 (r = 0.886), i.e. the KL is driven by mass placed on wrong/missing labels rather than by small probability shifts.

### 2.2 Problem size (n, m) effects

T=2 official replay (250 cases):

| n, m | cases | median per-det KL | missing-entity cases | entity coverage (mean) | assignment-history coverage (mean) |
|---|---|---|---|---|---|
| 1, 1 | 71 | 0.0445 | 22 (31%) | 0.845 | 0.534 |
| 1, 2 | 60 | 0.1482 | 22 (37%) | 0.861 | 0.151 |
| 2, 1 | 57 | 0.0890 | 16 (28%) | 0.906 | 0.466 |
| 2, 2 | 62 | 0.1639 | 31 (50%) | 0.859 | 0.082 |

Failure severity scales with the number of detections (m), not with entity count (n). Assignment-history coverage collapses from ~0.5 (m=1) to ~0.08–0.15 (m=2), because the two-epoch history space grows multiplicatively in m.

---

## 3. ESS and weight analysis

### 3.1 T=1

In the 120-case instrumented replay, T=1 never resamples (`resampled` fraction 0.00) and ESS is saturated at 512 for every case. MH never runs (`mh_performed` 0.00). This is expected: with the posterior proposal, weights are `log w = log Z` per epoch and ESS stays high; T=1 has a single epoch so there is no resampling trigger and no MH opportunity. T=1 is therefore not a test of resampling or MH; it tests single-epoch proposal/weighting only.

### 3.2 T=2

In the 80-case instrumented replay, T=2 ESS is variable and is the strongest single predictor of per-det KL:

- Correlation r(ESS, per-det KL) = **-0.816**.
- Correlation r(resampled, per-det KL) = +0.700 (resampling occurs in 9–35% of cases depending on n,m).
- Correlation r(mh_performed, per-det KL) = +0.700 (MH only runs when resampling occurs).
- ESS medians by n,m: (1,1) 485, (1,2) 269, (2,1) 500, (2,2) 477.

Interpretation: low ESS identifies the cases that resample, and resampling is where birth histories are lost. However, ESS being high does not guarantee history support — a particle set can have high ESS yet still contain no representative of a high-mass birth history if that history was never sampled or was dropped earlier. ESS measures weight concentration, not history coverage.

### 3.3 Weight accounting

Weight accounting was verified to 2.84e-14 in the C1 audit and is not implicated. The posterior proposal gives `q_a = p(a|T)p(z|a)/Z`, `log w = log Z`, `k_actual = 1`, with the Γ term dropped. The regression tests confirm `_current_epoch_target` is non-constant and matches `_evaluate_one_assignment`. Weight degeneracy is a sampling-distribution problem, not an accounting problem.

---

## 4. Proposal-support analysis

### 4.1 Enumeration support

- `assignment_cap = 256`, `search_node_cap = 256`, `tail_tolerance = 1e-4`.
- For the small T=2 cases (m ≤ 2, n ≤ 2), the per-epoch number of structurally allowed assignments is at most ~14, so the cap is not binding and enumeration is effectively exact. The T=2 support failures are therefore not caused by enumeration truncation.
- For the largest T=1 cases (m = 4, n = 3), the per-epoch count is 304 > 256, so the top-K enumeration can truncate the tail. This plausibly contributes to the 3 T=1 structural violations and to some above-floor omissions, but it cannot explain the T=2 birth-history loss.

### 4.2 Structural proposal-support violations

A structural violation is recorded when a label with exact probability p > 1/N is absent and `(1-p)^N < 0.01`, i.e. its absence is statistically implausible under a supporting proposal.

- Ordinary run: 3 (T=1), 63 (T=2).
- 250-case T=2 replay: 8 cases, 12 violations; their median per-det KL = 0.8046 (vs 0.10068 overall). These are the most severe cases.
- These violations are evidence of proposal exclusion that is not explainable by finite sampling alone.

### 4.3 Does the posterior proposal support births?

The posterior proposal samples one assignment per particle from `q_a(a) = p(a|T)p(z|a)/Z` over the enumerated assignments, which includes birth choices. In principle every birth assignment with positive mass is in the support of q_a. However, with 512 particles and a history space that grows multiplicatively across epochs, a birth assignment that is high-mass in one epoch but requires a specific prior-epoch history can still receive zero particles: the particle must have sampled the compatible prior history first. The proposal is locally optimal per epoch but not history-aware, so it does not guarantee history coverage. This is a structural limitation of sequential importance sampling, not a bug in the proposal.

---

## 5. Missing-entity analysis

- Ordinary run: 386 missing entities, all at T=2, all epoch-0 births (`b0_*`), zero initial entities.
- 250-case replay: 91/250 cases (36.4%) have at least one missing entity; 98 missing entities total; median entity coverage in those cases 0.667; median assignment-history coverage 0.100.
- Missing-entity cases are more frequent with more detections: 50% of (n=2, m=2) cases vs 28–37% for smaller m.
- Mechanism: a birth entity exists in a particle only if that particle's history contains the birth assignment. Resampling at epoch 1 replicates particles whose epoch-0+epoch-1 joint history has high weight and discards the rest; if no surviving particle contains a particular epoch-0 birth, that entity disappears from the continuous marginal. Because survival probability is 1.0 in this synthetic model, initial entities never disappear; only births do.
- Forced resampling does not change missing-entity counts (paired 50 T=2 cases: 0 improved, 0 worsened, 50 unchanged). This indicates the loss is not caused by the ESS trigger threshold but by absence of the birth history from the particle set in the first place.

---

## 6. History-survival analysis

- Assignment-history coverage: T=1 0.4595, T=2 0.3132. At T=2, only ~31% of exact two-epoch assignment histories receive any particle.
- The number of distinct discrete histories per particle set (unique histories) has median 6.5–15 at T=2 depending on n,m, out of 512 particles — i.e. many particles share a small number of histories, and a large fraction of the exact history space is unrepresented.
- Histories are lost at resampling: resampling copies high-weight particles verbatim (including their full `discrete_history`), so a history that is not in a surviving particle cannot be recovered later. There is no mutation or re-proposal of past epochs in the production path.
- The smoothing step (`smooth_lag`) operates on retained history and log evidence but does not alter particles or reintroduce histories.
- Checkpointing at τ uses the forward-filtering posterior after all evidence through τ (interim AI-018 position), so smoothing reweighting accounts for evidence after τ only; this is consistent with production but does not restore dropped histories.

---

## 7. Forced-resampling comparison

Case IDs match exactly between the ordinary run and the forced diagnostic for the first 100 T=1 and 50 T=2 cases, so paired comparisons are valid for those subsets. The diagnostic sample is small and is not a gate result.

Paired deltas (forced − ordinary), T=2, n=50:

| Metric | median delta | improved | worsened | unchanged |
|---|---|---|---|---|
| per-det KL | +0.0008 | 23 | 26 | 1 |
| full-assignment KL | +0.0272 | 20 | 29 | 1 |
| continuous error | 0.0000 | 8 | 18 | 24 |
| support failures (raw) | 0.0000 | 5 | 8 | 37 |
| above-floor omissions | 0.0000 | 4 | 5 | 41 |
| structural violations | 0.0000 | 1 | 0 | 49 |
| missing entities | 0.0000 | 0 | 0 | 50 |
| entity coverage | 0.0000 | 0 | 0 | 50 |
| assignment-history coverage | 0.0000 (mean +0.0155) | 12 | 20 | 18 |

T=1, n=100: per-det KL median delta 0.0000 (43 improved, 50 worsened); continuous error unchanged in all 100 cases; missing entities unchanged (0 in both).

Interpretation:

- Forced resampling does not improve T=2 medians; it slightly worsens full-assignment KL (+0.0272 median) and continuous error.
- It does not recover missing entities or assignment histories.
- It does not reduce structural violations (49/50 unchanged).
- It is consistent with the conclusion that weight degeneracy is a correlate, not the root cause: forcing more resampling replicates the same dominant histories and does not reintroduce lost ones.
- The forced diagnostic is small (100/50) and cannot be treated as conclusive.

---

## 8. Algorithmic root causes

Ranked by evidence strength:

1. **Birth-history loss during resampling (strong).** All 386 missing entities are epoch-0 births; entity coverage is 1.0 at T=1 and 0.8698 at T=2; forced resampling does not recover them. Resampling copies particles verbatim and discards alternative histories.
2. **MH rejuvenation is current-epoch only by construction (strong).** `_rejuvenate_current` sets `use_full_lag = False` with an explicit comment: the full-lag target does not represent death transitions or proposition factors and is too expensive. The current-epoch target (`_current_epoch_target`) reassigns only the current epoch's detections and cannot reintroduce a birth history that was lost in a previous epoch, nor can it create continuous state for an entity absent from the particle. MH therefore cannot address the observed history problem by design.
3. **ESS degeneracy at T=2 (strong, correlational).** r(ESS, per-det KL) = -0.816. Low ESS coincides with resampling, which coincides with history loss. Causation is inferred via the mechanism in (1), not demonstrated by correlation alone.
4. **Combinatorial history space vs. 512 particles (moderate).** Assignment-history coverage 0.3132 at T=2; unique-history counts are small relative to 512. The particle budget is fixed by restriction; a controlled particle-count ablation would quantify this but is not authorized as a remedy here.
5. **Enumeration tail truncation for large T=1 cases (moderate).** m=4, n=3 gives 304 structurally allowed assignments vs. cap 256. Plausibly contributes to 3 T=1 structural violations and some above-floor omissions; not the cause of T=2 birth loss.
6. **Structural proposal-support violations (moderate).** 63 cases at T=2 where absence is statistically implausible under a supporting proposal (median KL 0.8046). Evidence of proposal exclusion not explainable by finite sampling alone.
7. **Finite-particle sampling (moderate, and possibly overstated by the harness metric).** The harness reports expected finite-sample coverage ~0.97, but that metric is computed over missed above-floor labels only, so it conditions on omission and cannot by itself separate finite sampling from systematic exclusion. The 63 structural violations are the cleaner evidence.

---

## 9. Finite-particle limitations

- The particle budget is 512 and is not changed by this investigation.
- For T=2, the exact history space grows multiplicatively in detections and epochs; 512 particles cannot represent all plausible histories even with a perfect proposal. This is a fundamental SMC limitation, not a defect.
- Forced resampling neither helped nor hurt missing entities, confirming that the problem is support (which histories are present), not the ESS threshold.
- The expected-coverage metric in the harness is computed over missed labels only; total above-floor label counts are not reported, so a clean finite-vs-systematic separation is not available from the saved artifacts. This is a limitation of the current instrumentation.

---

## 10. Relevant published methods

1. **Resample-move (Gilks & Berzuini 2001; Doucet & Johansen 2011).** After resampling, apply MCMC moves with the correct invariant distribution over a fixed lag to reintroduce diversity. Mechanism: Markov kernel targets the smoothing distribution over the lag window. Assumptions: kernel mixes adequately; cost scales with lag. Fits RHAN-ATLAS partially: MH infrastructure exists, but the full-lag target is disabled. Could address (1) and (6) if the target is completed. Failure modes: cost; poor mixing; cannot create histories absent from all particles unless the kernel can propose new discrete states.

2. **Fixed-lag smoothing / block sampling (Doucet et al. 2006).** Sample the entire lag block `x_{n-L+1:n}` at time n instead of only `x_n`, discarding previous lag samples. Reduces degeneracy by construction. Assumptions: block is small enough to enumerate/sample. Fits: assignment enumeration already enumerates per-epoch assignments; a block sampler would enumerate joint two-epoch assignments, which is exactly what the exact reference does. Could directly address (1) and (4). Failure modes: exponential growth of joint assignment space; cost; memory.

3. **Auxiliary particle filter (Pitt & Shephard 1999).** Pre-weight particles by an approximation of the upcoming observation likelihood before sampling, concentrating particles in high-likelihood regions. Fits: could reduce ESS degeneracy (3) by improving the predict/update weighting, but the filter already uses a locally optimal posterior proposal per epoch, so gains may be marginal. Does not by itself preserve histories. Failure modes: requires a good predictive likelihood; can increase variance if the approximation is poor.

4. **Roughening / artificial dynamics (Gordon et al. 1993).** Add small noise to resampled states. Fits poorly: addresses continuous-state impoverishment, not discrete assignment-history support. Would not recover missing births. Failure modes: variance inflation; does not affect discrete histories.

5. **Better assignment proposals / history-aware proposals.** Instead of sampling one assignment per particle from the current-epoch posterior, stratify sampling across high-mass assignment histories or inject particles for high-mass births. Fits: directly targets (1) and (4). Failure modes: changes the proposal and requires weight correction; may increase cost; must preserve unbiasedness.

6. **Stratified/systematic resampling by history.** Resample with constraints ensuring minimum representation of distinct assignment histories or birth entities. Fits: directly prevents (1). Failure modes: biased if not carefully constructed; may preserve low-weight histories at the expense of high-weight ones.

7. **Rejuvenation of retained histories (MH over past epochs).** Reassign past epochs' detections using future evidence. Fits: this is what the disabled full-lag target attempts. Failure modes: same as (1); additionally, the current full-lag target does not handle deaths or factors.

---

## 11. Candidate remedies

| Remedy | Addresses | Implementation change | Risk |
|---|---|---|---|
| Complete and enable full-lag MH target (deaths + factors + cost optimization) | 1, 2, 6 | Medium-high (inference/mh.py, filter.py) | Mixing/cost; cannot create entirely absent histories |
| Block sampling over two-epoch assignments (joint enumeration) | 1, 4 | Medium (dispatch/enumeration, filter step) | Exponential enumeration cost |
| History-stratified resampling / birth support maintenance | 1, 4 | Medium (resample.py) | Bias risk if not unbiased |
| Increase assignment_cap for large T=1 cases (256 → 512) | 5 | Low (config) | Cost; may not change medians |
| History-aware proposal (birth injection) | 1 | Medium (filter._apply_assignment) | Weight correction complexity |
| Auxiliary particle filter weighting | 3 | Medium (predict/update) | Marginal gain; complexity |
| Roughening | none relevant | Low | Variance inflation; no history effect |

None of these is implemented by this investigation (restriction: no production algorithm changes).

---

## 12. Recommended minimum correction

The minimum correction that targets the demonstrated root cause (birth-history loss that MH cannot currently repair) is:

1. **Enable history-aware rejuvenation**, but only after completing the full-lag MH target so it represents death transitions and proposition factors (currently it does not). This is the smallest change that lets MH reintroduce alternative histories within the retained lag, rather than only reassigning the current epoch.
2. **Add birth-support maintenance to resampling**: ensure that birth entities present in the exact posterior's high-mass histories retain at least a minimum particle count after resampling, using an unbiased stratified scheme. This directly prevents the 386 missing-entity cases.
3. **Raise the assignment enumeration cap for T=1 high-detection cases** (m=4, n=3) from 256 to at least the structural count (304+) to remove tail truncation; this is a low-risk config change.

Do not change the particle budget, thresholds, or the posterior proposal contract.

---

## 13. Required validation experiment

A controlled ablation under the frozen contract, run as separate G4 executions (not mixed into gate metrics):

- Baseline: current frozen configuration (512 particles, ADR-017 Option A).
- Variant A: assignment_cap 512 (T=1 high-detection tail).
- Variant B: full-lag MH target enabled (small T=2 subset first, e.g. 100 cases, before full 1000).
- Variant C: history-stratified resampling / birth support.
- Combined variant if A/B/C individually help.

Metrics per variant: per-det KL (median, p95, p99), full-assignment KL, continuous error, missing entities, entity coverage, assignment-history coverage, structural violations, ESS distribution, unique-history counts, runtime.

Sample sizes: 1000 T=1 and 1000 T=2 per variant, same seed bases (20260426 / 20260427) and seed offset 0, so results are directly comparable to the frozen run.

---

## 14. Expected resource requirements

- One full G4 run (1000 T=1 + 1000 T=2, 512 particles): ~3524 s (observed 3523.7 s), ~2 MB report JSON.
- Instrumented replay (ESS/unique capture) for 120 T=1 + 80 T=2: ~268 s (observed).
- Official-metric replay for 250 T=2: ~545 s (observed).
- A three-variant ablation (A, B, C) plus baseline: ~4 × 3524 s ≈ 3.9 h of compute, plus analysis.
- Storage: one report JSON per variant (~2 MB each); instrumented replays ~1–2 MB.

---

## 15. Remaining uncertainties

1. Whether the above-floor omissions are predominantly finite-sample or systematic cannot be settled from the saved artifacts, because the harness's expected-coverage metric conditions on omission and total above-floor label counts are not reported. The 63 structural violations are the cleanest evidence of systematic exclusion.
2. The full-lag MH target is unimplemented for death transitions and proposition factors, so its benefit for history support is projected, not demonstrated.
3. AI-018 (checkpoint/MH target semantics) is unresolved and constrains any full-lag MH work.
4. No continuous finite-horizon FL-RBPF exact reference exists; continuous quantities remain partially validated.
5. The forced-resampling diagnostic is small (100/50) and, although case IDs match exactly for that prefix, it cannot support population-level conclusions.
6. Whether increasing the enumeration cap changes T=1 medians is untested.
7. Whether history-stratified resampling can be made unbiased in this assignment setting is an open design question.

---

**Final statement: G4 remains FAIL.** This report is forensic only; no production algorithm, threshold, particle budget, or gate verdict was changed, and no Git commit was made.
