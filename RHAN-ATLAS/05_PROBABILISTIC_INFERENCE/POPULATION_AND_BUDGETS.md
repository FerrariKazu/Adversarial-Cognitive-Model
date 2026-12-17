# Particle Population and Budgets

**Status:** NORMATIVE · **Version:** 1.1

This document is the single authority for particle population sizes, assignment
budgets, working memory, and persistence. Other inference documents reference it;
they do not restate different numbers.

## 1. Populations

| Quantity | Symbol | Initial profile | Definition |
|---|---|---:|---|
| Parent population | `N_parent` | 512 | particles entering epoch `t` after the previous epoch's resampling and lag advance |
| Candidate child population | `N_candidate` | 512 | children produced by assigning exactly one sampled assignment to each parent |
| Retained population | `N_retained` | 512 | particles written to the belief snapshot after resampling policy is applied |
| Checkpoint population | `N_checkpoint` | 512 | particles in each boundary checkpoint |
| Maximum persistent particles | `N_persistent,max` | 1536 | active 512 + two checkpoints × 512 |

The invariant is `N_candidate = N_parent` and
`N_retained = N_parent = 512` in the initial profile. There is **no** top-K child
expansion and no hidden candidate multiplier. A parent with no detections still
produces one child with the empty assignment; a parent with `K_actual`
enumerated assignments produces one child after uniform sampling.

The retained budget is 512 and may not be reduced to make a bound pass. A
deployment profile may lower it only by a new versioned config and a new ADR; a
run may not silently change it.

## 2. Assignment budget

| Budget | Value | Scope | Exhaustion result |
|---|---:|---|---|
| `assignment_cap` | 64 | unique assignments enumerated per parent | `INCOMPLETE/ASSIGNMENT_TAIL` if mass bound exceeds tolerance |
| `search_node_cap` | 4096 | B&B nodes expanded per parent | `INCOMPLETE/BUDGET` |
| `assignment_work_cap` | `N_parent × assignment_cap = 32768` | assignment evaluations per epoch | `INCOMPLETE/BUDGET` |
| `search_work_cap` | `N_parent × search_node_cap = 2097152` | B&B nodes per epoch | `INCOMPLETE/BUDGET` |

`assignment_cap` counts assignments; `search_node_cap` counts search nodes. They
are not interchangeable and are audited separately.

## 3. Assignment strategy

The one operational mechanism is:

1. enumerate at most `assignment_cap` unique assignments for the parent, in
   descending target mass;
2. sample exactly one assignment uniformly from the enumerated set with the
   dedicated RNG stream;
3. use `q_a(a) = 1/K_actual`, so the log proposal correction is
   `-log q_a(a) = log K_actual`;
4. carry the assignment's mass and the correction in the one weight equation in
   `IMPORTANCE_WEIGHTING.md`;
5. report the assignment tail bound for the sampled parent.

No top-K retention, no beam search, and no "sample proportional to target" variant
is active in this profile. Alternatives are not permitted at runtime.

## 4. Global particle reduction

After the full epoch batch is weighted and normalized:

1. compute `ESS = 1 / Σ_k (w^{(k)})²` on the 512 candidate children;
2. if `ESS < ess_fraction × N_retained` (`0.5 × 512 = 256`), run systematic
   resampling once to 512 particles;
3. otherwise retain the 512 children without resampling;
4. exact duplicate coalescence may run before step 2 only when all fields are
   bit-identical; coalescence may reduce the count below 512, in which case
   resampling restores 512;
5. no resampling occurs between evidence factors or between assignment
   candidates.

Resampling is the only global particle-reduction mechanism. It is not a
likelihood correction and does not change the target.

## 5. Working memory

Let:

```
S_particle   = 8192 bytes   # conservative per-particle record
S_assignment = 512 bytes    # per enumerated assignment record
L            = 30 epochs    # maximum lag
```

The hard working-memory bound is:

```
M_work = N_parent   × (S_particle + assignment_cap × S_assignment)
       + N_candidate × S_particle
       + L × N_retained × S_particle
```

Initial profile:

```
512 × (8192 + 64×512) = 20,971,520 B
512 × 8192             =  4,194,304 B
30 × 512 × 8192        = 125,829,120 B
M_work                 = 150,994,944 B ≈ 144 MiB
```

The configured hard cap is `max_working_memory_mb = 256`. At startup the runtime
computes `M_work` from the actual config; if it exceeds the cap, startup fails
with `CONFIG_MEMORY_EXCEEDED`. At runtime, if measured working memory exceeds the
cap, the epoch returns `INCOMPLETE/BUDGET`; it does not silently reduce
`assignment_cap` or the particle count.

`S_particle` and `S_assignment` are accounting constants, not serialized layout
promises. The serialized layout is in `PARTICLE_MODEL.md`; the constants must be
re-derived and versioned if that layout grows.

## 6. Persistence

- Live belief snapshot: 512 particles.
- Boundary checkpoints: last two, 512 particles each.
- Maximum persistent particle records: `512 + 2×512 = 1536`.
- A third checkpoint evicts the oldest only after the new checkpoint is fsynced
  and its hash verified.
- Persistent records are content-addressed; a corrupted checkpoint is not counted
  as valid and is replaced from its parent chain.

## 7. Configuration keys

These keys are normative and appear in `11_SOFTWARE_ENGINEERING/CONFIGURATION.md`
and `runtime_defaults.json`:

```
particles_parent: 512
particles_candidate: 512
particles_retained: 512
max_persistent_particles: 1536
max_working_memory_mb: 256
assignment_cap: 64
search_node_cap: 4096
assignment_work_cap: 32768
search_work_cap: 2097152
tail_tolerance: 1e-4
ess_fraction: 0.5
```

A value outside its hard bound is a startup error. No silent clamp.
