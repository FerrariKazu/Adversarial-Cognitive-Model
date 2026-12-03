# FL-RBPF Specification

**Status:** NORMATIVE · **Version:** 1.2
**Change record:** v1.2 resolves register AI-011 — the dangling `RUNTIME_LIFECYCLE.md`
companion reference (the file was never materialized) is replaced by pointers to the
C1-C implementation note and the runtime-lifecycle verification harness. The step
order below is unchanged and remains normative.

## 1. One-epoch lifecycle

The order below is normative; no component may reorder these steps without a new
ADR. There is no separate machine-readable lifecycle companion document: the
implementation note for the checkpoint/MH/smoothing steps is
`WAVE_02_C1_C_CHECKPOINT_MH_SMOOTHER.md`, and the step order is enforced by the
`14_VALIDATION/harness/verify_runtime_lifecycle.py` harness (register AI-011,
resolved 2026-11-27).

```
1. canonicalize O_t
   - collapse exact retransmissions to one witness
   - compile provenance and dependence records
   - reject schema-incompatible records before inference

2. for each parent particle k = 1..N_parent (512):
   a. propagate existence, motion, birth/death, and categorical state
      using the transition prior
   b. enumerate at most assignment_cap=64 unique assignments
      (Murty for additive, B&B otherwise)
   c. sample exactly one assignment uniformly from the enumerated set
   d. compute the target/proposal log-weight increment (one equation)
   e. update each associated/birth UKF with its geometry measurement
   f. update categorical posteriors
   g. apply each dependent evidence group once
   h. emit exactly one candidate child
   -> N_candidate = 512

3. normalize log weights once over the complete epoch batch (logsumexp)

4. compute ESS on the normalized candidate weights
   - if ESS < 0.5 × N_retained (=256): systematic resample once
   - otherwise: no resample

5. if the lag is full AND step 4 resampled:
      run two MH rejuvenation sweeps over the lag
   else:
      skip rejuvenation and record the reason

6. if the lag is full:
      tau = t - L + 1
      write the forward filtering boundary checkpoint at tau
      drop epochs < tau from the live lag
      advance the lag window to [tau, t]

7. compute smoothed marginals for the retained lag using only factors
   with epoch > tau

8. write belief snapshot (version increment), audit entries, and status
```

Steps 4 and 5 are distinct. Resampling is a weight equalization; MH is a
state-space move. A resample does not imply MH unless the lag is full, and MH
never creates a new assignment, observation, or factor.

## 2. Fixed lag

`L = 30` epochs, additionally capped at `2.0 s` of capture time. The lag holds
`d_{t-L+1:t}` and per-epoch sufficient statistics. It is a sliding window, not a
second posterior.

Smoothing reweights trajectories using only factors with epoch `> tau` for the
marginal at `tau`; factors at or before `tau` are already in the boundary
checkpoint and are not re-applied. The boundary checkpoint is the **forward
filtering** posterior at `tau`, never the smoothed marginal. See
`FIXED_LAG_SMOOTHING.md` and `BOUNDARY_CHECKPOINT.md`.

## 3. Status

```
InferenceStatus {
  state: COMPLETE | INCOMPLETE | FAILED,
  reason: null | ASSIGNMENT_TAIL | NO_ADMISSIBLE_BOUND
          | PARTICLE_DEPLETION | NUMERICAL | BUDGET,
  assignment_tail_bound: float | null,
  ess: float,
  n_particles: int,
  resampled: bool,
  mh_performed: bool,
  rejuvenation_acceptance: [float, float] | null,
  unique_discrete_histories: int,
  diversity_status: OK | LOW_DIVERSITY,
  budget: {
    assignments_evaluated: int,
    search_nodes_expanded: int,
    computations_used: int,
    requests_used: int
  }
}
```

`INCOMPLETE` is a first-class output. A decision computed from it must report the
reason and may not claim the omitted-mass guarantee.

`PARTICLE_DEPLETION` requires `ESS <= 1 + 1e-9` or all weights `-inf`. An ESS
strictly below 1 is mathematically impossible for normalized weights and is
reported as `NUMERICAL`, not as depletion. `LOW_DIVERSITY` (unique discrete
histories / `N_retained` < `0.05`) is a diversity flag, not a depletion failure;
it forces abstention or a limitation in any decision that relies on a confident
posterior.

## 4. Population and budgets

The authoritative definitions are in `POPULATION_AND_BUDGETS.md`:

- parent 512, candidate 512, retained 512;
- `assignment_cap=64` per parent, total 32,768 assignment evaluations/epoch;
- `search_node_cap=4096` per parent, total 2,097,152 B&B nodes/epoch;
- working-memory cap 256 MiB;
- persistent particles at most 1,536 (active 512 + two checkpoints).

No document may use a different particle count for the initial profile.

## 5. Determinism

Given the same input records, config, model artifacts, and seed, the pipeline must
produce identical particles, weights, checkpoints, and decisions. Randomness uses
`numpy.random.Generator(PCG64(seed))` with explicit stream keys:

```
assignment_sampling
mh_reassignment
mh_swap
resampling_uniform
birth_sampling
```

A stream key is consumed in lifecycle order; no component draws from another
component's stream. Floating-point reductions use fixed-order deterministic
sums (or `math.fsum` for scalar accumulations) and the configured thread count.
