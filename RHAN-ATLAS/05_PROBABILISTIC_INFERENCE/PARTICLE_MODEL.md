# Particle Model

**Status:** NORMATIVE · **Version:** 1.1

## Structure

```
Particle {
  weight: float64                    # normalized at snapshot boundaries
  existence: {entity_id: bool}       # ξ
  discrete_history: EpochDiscrete[L] # assignments, births, deaths, misses, clutter
  continuous: {entity_id: UKFState}  # mean + lower-triangular sqrt covariance
  categorical: {entity_id: CategoricalState}
  open_groups: OpenGroupSummary
  ancestry: uint64[L]                # lineage ids, one per lag epoch
  particle_id: uint64
}
```

`EpochDiscrete {epoch, assignment_id, born[], died[], missed[], clutter[],
assignment_tail_bound, assignment_sampled_uniformly}`.

`born[]` contains detection ids that created new identities; `missed[]` contains
active entity ids represented by dummy rows; `clutter[]` contains detection ids
assigned to private clutter slots.

## Populations

| Population | Count | Owner |
|---|---:|---|
| Parent | 512 | SS7 |
| Candidate child | 512 (one per parent) | SS7 |
| Retained | 512 | SS7 |
| Checkpoint | 512 | SS13 persistence |
| Maximum persistent | 1536 | storage |

The authoritative definitions, memory formula, and budget counters are in
`POPULATION_AND_BUDGETS.md`. A particle set with a different count is outside the
initial profile.

## Operations

| Operation | Input | Output | Notes |
|---|---|---|---|
| `propagate` | particle, transition model | particle | survival, motion, birth sampling |
| `enumerate` | particle, detections | assignments + tail bound | Murty / B&B |
| `sample_assignment` | enumerated set, RNG | one assignment | uniform, `q_a=1/K_actual` |
| `weight` | particle, channels | log-weight increment | one equation, no double counting |
| `resample` | particle set | 512 particles | systematic, only if ESS < 256 |
| `rejuvenate` | particle set, lag | particle set | two MH sweeps iff resampled and lag full |
| `coalesce` | particle set | particle set | exact duplicates only |
| `checkpoint` | particle set, epoch | boundary checkpoint | forward filtering, normalized |

## Serialization

Particles are serialized as a header JSON plus typed arrays:

```
weights          (N,)          float64
existence        (N,E)         uint8
means            (N,E,8)       float64
sqrt_cov         (N,E,8,8)     float64   # lower triangular, P = S S^T
categorical      (N,E,K)       float64
ancestry         (N,L)         uint64
particle_ids     (N,)          uint64
```

Endianness little; version in header. A SHA-256 checksum covers the arrays. The
serialized layout is versioned; the memory accounting constants in
`POPULATION_AND_BUDGETS.md` are re-derived if the layout changes.

## Memory ownership

SS7 owns the live particle set. Other components receive copies or read-only
views. No component may hold a mutable reference across a belief version.
`BeliefSnapshot` carries artifact references for the filter and smoothed history;
it does not expose mutable arrays.

## Coalescence

Two particles may merge only if all of the following are bit-identical:
discrete history, existence, continuous means, square-root covariances, categorical
distributions, open-group summaries, and required ancestry. Weights are summed.
No approximate Gaussian-mixture merging in the initial profile. Coalescence may
reduce the count below 512; the subsequent resampling policy restores 512.

## Initialization

At `t=1`:

1. sample existence from the prior;
2. sample existing continuous state from the transition prior conditioned on the
   initial detection when one exists, otherwise from the birth prior;
3. for births, sample from `p_birth(x)`; the birth proposal is the birth prior,
   so the geometry likelihood is applied once in the target, not in the proposal;
4. sample categorical state from the ontology prior;
5. assign uniform weights;
6. create exactly 512 particles.

No detection-conditioned birth proposal is active in the initial profile.
