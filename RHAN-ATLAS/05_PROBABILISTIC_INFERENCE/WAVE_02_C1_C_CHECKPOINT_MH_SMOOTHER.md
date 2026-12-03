# C1-C Lifecycle, Checkpoint, MH, and Smoothing — Implementation Note

**Status:** PARTIAL / verified in the stated domain · **Date:** 2026-11-27  
**Parent:** `WAVE_02_C1_PROBABILISTIC_INFERENCE.md`  
**Predecessor:** `14_VALIDATION/WAVE_02_C1_G4_FORENSIC_REPORT.md`

## 1. Deterministic checkpoint/resume

`rhan_atlas/belief/checkpoint.py` now stores:

- every particle field needed to continue, including discrete history, continuous
  UKF states, categorical states, existence, ancestry, and open groups;
- all six RNG streams (`survival`, `birth`, `assignment`, `resampling`,
  `mh_reassign`, `mh_swap`) with the PCG64 bit-generator identity and full
  bit-generator state;
- filter epoch, last timestamp, version, and sampler-version identifiers;
- optional full history and epoch log evidence.

`BeliefFilter.export_state()` and `BeliefFilter.import_state()` round-trip that
state.  A process-restart test serialises the state, starts a fresh Python
process, imports it, steps the next observation, and requires exact equality of
the particle payload.  The same-process resume test is also exact.

The checkpoint store’s legacy boundary-checkpoint fields remain; the new
`read()` path reconstructs them from disk.  No checkpoint is written as part of
the G4 harness, so this does not alter G4 evidence.

**Verified:** `test_export_import_is_deterministic` and
`test_export_import_across_process_restart` pass.

**Limitation:** the resume state is tied to the current sampler-version strings.
A build with different sampler semantics must reject the state rather than
silently continue.

## 2. MH target

### 2.1 Defect found by forensics

`_rejuvenate_current` previously passed `lambda state: 0.0` as the MH target.
With forced resampling this increased T=1 per-detection KL from `0.0068` to
`0.4977`.  The MH kernel had no posterior restoring force.

### 2.2 Current implementation

- `_current_epoch_target` evaluates the exact current-epoch log-joint from the
  stored predicted states: assignment prior, detector channel, geometry or
  clutter channel, existence/miss term, and the same assignment enumeration
  used by the filter.
- `_lag_target` re-evaluates every retained epoch from `LagEpochRecord`,
  propagating the updated Gaussian states forward.  It is implemented and
  tested for G4-style cases, but is **not enabled** in the normative
  512-particle production path: it has no death/factor support yet and its
  per-proposal propagation is too expensive for the full G4 batch.  The
  exact current-epoch target is the production default.
- Assignment enumeration is cached per lag record.
- `mh_step` now draws a separate acceptance uniform; the kind-selection draw was
  previously reused for acceptance.
- The MH transition matrix is checked against detailed balance for a small
  enumerated state space in
  `test_mh_transition_matrix_satisfies_detailed_balance`.

**Verified domain:** G4-style cases with unit survival and no factors.  In the
small forced-resampling ablation, MH no longer degrades the T=1/T=2 marginals;
with full-lag enabled, T=2 full-assignment KL improved while per-detection KL
was essentially unchanged in the 10-case probe.

**Unsupported / limitation:** `_lag_target` does not represent death
transitions or proposition-factor likelihoods.  When those are present the
filter falls back to the exact current-epoch target.  A full factor-aware
fixed-lag target remains open.  Birth-structure consistency is enforced by
rejecting proposals that reference an absent entity, but the particle’s
`born`/`entity_ids` summary is not rewritten by a birth-changing MH move.

## 3. Independent exact smoother

`rhan_atlas/verification/smoother_reference.py` exposes
`exact_smoother`, built on the independent exhaustive reference.  The reference
now retains post-update Gaussian states at every epoch, so
`continuous_marginals[epoch]` is the exact smoothed moment for that epoch, not
the final epoch’s state reused backwards.

`harness/smoother_check.py` compares production `smooth_lag` with the exact
smoother for T=2 cases.  On 80 epoch comparisons (40 cases):

| Metric | Median | p95 | Max |
|---|---|---|---|
| Discrete smoothed KL | 0.00625 | 0.12075 | 0.44901 |
| Discrete smoothed TV | 0.01689 | 0.06962 | 0.10786 |
| Continuous smoothed error | 0.02242 | 1.0 | 1.0 |

`16` exact entities were absent from the production smoothed support, which is
why the continuous p95/max is `1.0`.  This is the same finite-particle support
problem seen in G4, not a UKF covariance failure.

**Supported domain:** at most two epochs and small assignment enumeration.
**Not supported:** proposition factors, non-unit survival, longer horizons.

## 4. What changed in production

- `rhan_atlas/belief/checkpoint.py`: RNG/sampler/full-resume state and particle
  payload helpers.
- `rhan_atlas/belief/filter.py`: export/import, exact current-epoch target,
  retained-lag target, record-chain bookkeeping, separate MH acceptance draw.
- `rhan_atlas/inference/mh.py`: separate acceptance uniform.
- `rhan_atlas/belief/types.py`: lag-record timestamp.
- `rhan_atlas/verification/flrbpf_reference.py`: per-epoch state history.
- `rhan_atlas/verification/smoother_reference.py`: independent smoother API.
- `RHAN-ATLAS/14_VALIDATION/harness/smoother_check.py`: comparison harness.
- `tests/test_rhan_atlas_c1_probabilistic.py`: resume, restart, detailed-balance,
  and smoother tests.

No gate threshold, particle budget, or Wave 4 boundary was changed.
