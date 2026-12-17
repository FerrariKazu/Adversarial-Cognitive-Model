# G4 Forensic Diagnosis — FL-RBPF Exact-Reference Comparison

**Status:** FORENSIC REPORT · **Date:** 2026-11-27  
**Scope:** diagnose the stored G4 failure before changing production inference.
No production algorithm, threshold, or particle budget was changed by this
phase.

## 1. Reproduction

The stored per-case reports (`g4_batch0..3.json`) reproduce the published
aggregate exactly:

| Metric | T=1 (1000 cases) | T=2 (200 cases) |
|---|---|---|
| Per-detection KL median | 0.007939 | 0.116176 |
| Per-detection KL p95 | 0.078919 | 0.884022 |
| Per-detection KL p99 | 0.126898 | 1.353328 |
| Full-assignment KL median | 0.042438 | 0.252940 |
| Full-assignment KL p95 | 0.293561 | 1.837272 |
| Continuous error median | 0.008823 | 0.078043 |
| Support failures (all) | 1774 | 311 |
| Support failures above `1/N` | 149 | 60 |

`g4_forensics.py --mode reproduce` is the reproduction entry point.

## 2. Metric definitions actually used

### 2.1 KL

`kl(exact, empirical)` computes `KL(P_exact || P_filter)`, the direction named
in the G4 proposal. It unions labels, adds `ε=1e-12` to every exact and
empirical probability, renormalises both, then sums `p log(p/q)`. This is
probability clipping by another name: it prevents infinities but does not
create empirical support.

### 2.2 Support failures

Two different counts are stored:

- `support_failures`: every exact label with probability `>1e-9` whose
  empirical count is zero.
- `support_failures_above_floor`: the same count restricted to exact labels
  with probability `>1/N`, where `N` is the particle count.

The first count includes labels that cannot be sampled reliably by any
finite-N particle set. At `N=512`, a label with probability `1e-3` has an
expected zero count of `exp(-0.512) ≈ 0.60`; labels near `1/N` are routinely
missing. The proposed “zero support failures” criterion was therefore applied
to a quantity that is not a support failure in the Monte Carlo sense. The
`above-floor` count is the more meaningful diagnostic, but even it can be
nonzero by chance.

### 2.3 Per-detection vs full-assignment KL

Per-detection KL marginalises over all assignments and is a low-dimensional
comparison (typically 2–7 labels). Full-assignment KL compares the entire
history and has combinatorial support (`K^T` categories). At `N=512`, many
valid histories are necessarily absent. The large difference between T=1
per-detection median `0.0079` and full-assignment median `0.0424` is therefore
expected support growth, not necessarily a filtering error.

### 2.4 Continuous error

For each entity present in the exact final marginal, the harness computes the
relative mean error and relative Frobenius covariance error, then takes the
maximum. If the entity is absent from the filter's final particle set, it
records `1.0`. The T=2 p95 of `1.0` is therefore a missing-entity/support
indicator, not a UKF covariance failure.

## 3. Weight audit

For 100 independent T=1 cases, every enumerated assignment was re-evaluated
through the production `_evaluate_one_assignment` and compared with the
independent exact reference:

- maximum absolute assignment log-joint difference: `2.84e-14`
- maximum absolute partition-function difference: `1.78e-15`
- mean absolute difference: `1.79e-15`

At T=1, the production likelihood contributions are neither omitted nor
double-counted. The UKF continuous update agrees with the dense Kalman
reference to numerical precision.

## 4. Proposal/target relationship

Production samples an assignment from the normalised posterior

```
q_a(a) = p(a|T) p(z|a) / Z,
Z = Σ_a p(a|T) p(z|a).
```

It then assigns `log w = log Z`, because

```
π(a) / q_a(a) = Z.
```

This is mathematically correct for the marginal observation likelihood and
is confirmed by the `1e-14` audit. It is **not** the operational profile written
in `IMPORTANCE_WEIGHTING.md` v1.1, which specifies a uniform proposal
`q_a(a)=1/K_actual` and an explicit `+log K_actual` correction. The code is
therefore internally consistent but the normative document and the
implementation describe two different proposals.

Consequences observed:

- At T=1 every particle receives the same `Z`; all weights are `1/N`, ESS is
  exactly `N`, and neither resampling nor MH runs.
- At T=2 the weights differ only through the per-history `Z`; ESS can fall
  below the trigger and MH can run. In the instrumented T=2 subset, resampling
  and MH each occurred in `31.7%` of cases.

The proposal choice must be frozen by an ADR: either restore the uniform
proposal and explicit `log K_actual`, or amend the normative document to the
posterior proposal and state that `log w = log Z`. It cannot remain
contradictory.

## 5. Instrumented production run

Subset: 36 T=1 cases and 60 T=2 cases, 512 particles, `lag_epochs=30`.

| Diagnostic | T=1 | T=2 |
|---|---|---|
| ESS median | 512.0 | 397.5 |
| ESS mean | 512.0 | 358.7 |
| Max weight median | 0.001953 | 0.002614 |
| Unique histories median | 9 | 12 |
| Resampled fraction | 0.0 | 0.317 |
| MH performed fraction | 0.0 | 0.317 |
| Support failures (all) | 69 | 105 |
| Support failures above `1/N` | 4 | 20 |
| Per-detection TV median | 0.0148 | 0.1303 |
| Per-detection max-abs median | 0.0142 | 0.1303 |

T=1 is a pure posterior-sampling estimator: no resampling, no MH, and low
discrete diversity because the assignment posterior has few effective modes.
T=2 compounds history diversity and begins to activate the resampling/MH path.

## 6. Ablations

### 6.1 Forced resampling without MH

Forcing one systematic resampling at every epoch does not change T=1 marginals
(equal weights make resampling a no-op distributionally). On T=2 it reduced
full-assignment KL median from `0.1873` to `0.1170` in the 30-case ablation
subset, consistent with reducing weight degeneracy.

### 6.2 Forced resampling with MH

With the production MH enabled (`mh_sweeps=2`), forced resampling degraded
T=1 per-detection KL median from `0.0068` to `0.4977`, and full-assignment KL
from `0.0376` to `1.2155`. T=2 degraded similarly (`0.0743` to `0.6698`
per-detection; `0.1873` to `2.2904` full-assignment).

Root cause: `_rejuvenate_current` passes a constant target `lambda state: 0.0`.
MH therefore performs a random walk under the proposal with no likelihood
restoring force. This is a production defect, not a metric artifact. It is
mostly hidden in the stored G4 run because T=1 never resamples and only about
one third of T=2 cases do.

## 7. Particle-count sensitivity

Fixed 30 T=1 / 20 T=2 case subset:

| Particles | T=1 per-det median | T=1 assign median | T=2 per-det median | T=2 assign median |
|---|---|---|---|---|
| 128 | 0.0619 | 0.1618 | 0.3731 | 0.9791 |
| 256 | 0.0256 | 0.1007 | 0.1841 | 0.9627 |
| 512 | 0.0065 | 0.0519 | 0.1941 | 0.6924 |

T=1 improves approximately as `1/N`, as expected for a Monte Carlo marginal.
T=2 does not improve monotonically on this small subset; temporal support and
which histories are sampled dominate the tail. A larger T=2 sample is needed
for a stable tail statement.

## 8. Seed sensitivity

Five independent particle seeds at 512 particles, fixed 30 T=1 / 20 T=2 cases:

| Seed | T=1 per-det median | T=1 assign median | T=2 per-det median | T=2 assign median |
|---|---|---|---|---|
| 0 | 0.01039 | 0.02755 | 0.09513 | 0.24731 |
| 1 | 0.00647 | 0.02836 | 0.10799 | 0.29039 |
| 2 | 0.00858 | 0.02726 | 0.12463 | 0.27738 |
| 3 | 0.00770 | 0.01866 | 0.13193 | 0.30708 |
| 4 | 0.00980 | 0.01892 | 0.10595 | 0.26186 |

Seed-to-seed variation is material but does not explain the T=2 failure by
itself. The T=2 per-detection median remains roughly 10–20 times the T=1
median.

## 9. Root-cause classification

### 9.1 Metric/acceptance-contract problems

1. **Support failures are counted against labels below the sampling floor.**
   The zero-support criterion cannot be met at finite N unless it is restricted
   to labels above `1/N` or replaced by a coverage criterion.
2. **Full-assignment KL is compared to a threshold designed for a
   low-dimensional marginal.** At T=1 the assignment support is already large;
   at T=2 it is combinatorial.
3. **Continuous error of `1.0` conflates a missing entity with a wrong
   covariance.** Missing-entity frequency should be reported separately.

### 9.2 Algorithmic errors

1. **MH target is constant.** Confirmed by forced-resampling ablation. This is
   the dominant algorithmic defect and must be fixed before MH can be used in
   G4 evidence.
2. **Proposal/document mismatch.** Posterior proposal vs normative uniform
   proposal. Arithmetic is correct, but the contract is not frozen.
3. **T=1 never exercises resampling or MH.** Equal weights suppress the path
   that the G4 contract is supposed to exercise.

### 9.3 Temporal inference / support

T=2 errors are dominated by histories that exist exactly but receive no
particle. The exact reference and the filter agree on continuous updates when
the same discrete history is present; the problem is which histories survive.

### 9.4 Continuous approximation

The 8-D UKF is not the leading error. At T=1 the continuous median error is
`0.0088`, and per-assignment likelihoods match to `1e-14`. T=2 continuous p95
of `1.0` is missing-entity support, not covariance bias.

## 10. Unresolved hypotheses

- Whether a uniform assignment proposal with correct `log K_actual` would
  improve or worsen G4 at fixed 512 particles. It changes the variance
  structure and activates resampling/MH, so it must be measured after the MH
  target is fixed.
- Whether T=2 full-assignment support can be made adequate at 512 particles,
  or whether the contract must use per-detection marginals plus a separate
  assignment-coverage statistic.
- Whether the low unique-history count at T=1 is only posterior concentration
  or also an ancestry/record defect. The exact marginal agreement suggests the
  former, but ancestry diversity should be tracked after resampling.

## 11. Recommended corrections

1. Fix the MH target before any further G4 claim. A constant target is not a
   valid rejuvenation kernel.
2. Freeze the proposal contract in an ADR and update `IMPORTANCE_WEIGHTING.md`
   to match the chosen implementation.
3. Restate the support criterion: report labels above `1/N`, coverage, and
   missing-entity counts separately; keep raw support counts as diagnostics.
4. Increase T=2 case count for a stable tail estimate.
5. Re-run G4 after C1-C corrections without changing the proposed thresholds.

## 12. Diagnostic commands

```bash
PYTHONPATH=".:/tmp/rhan_verify_venv/lib/python3.10/site-packages" \
python3 RHAN-ATLAS/14_VALIDATION/harness/g4_forensics.py --mode reproduce
python3 RHAN-ATLAS/14_VALIDATION/harness/g4_forensics.py --mode weights
python3 RHAN-ATLAS/14_VALIDATION/harness/g4_forensics.py --mode instrument --n1 40 --n2 60
python3 RHAN-ATLAS/14_VALIDATION/harness/g4_forensics.py --mode sweep --n1 30 --n2 20
python3 RHAN-ATLAS/14_VALIDATION/harness/g4_forensics.py --mode seeds --n1 30 --n2 20
python3 RHAN-ATLAS/14_VALIDATION/harness/g4_forensics.py --mode ablate --n1 40 --n2 30
```
