# Configuration

**Status:** NORMATIVE · **Version:** 1.1

## Typed config

```
RuntimeConfig {
  seed: int = 0

  particles_parent: int = 512
  particles_candidate: int = 512
  particles_retained: int = 512
  max_persistent_particles: int = 1536
  max_working_memory_mb: int = 256

  lag_epochs: int = 30
  lag_seconds: float = 2.0
  max_entities: int = 8

  assignment_cap: int = 64
  search_node_cap: int = 4096
  assignment_work_cap: int = 32768
  search_work_cap: int = 2097152
  tail_tolerance: float = 1e-4

  ess_fraction: float = 0.5
  mh_sweeps: int = 2
  mh_mix: [float, float] = [0.7, 0.3]

  computation_budget: int = 3
  sensing_budget: int = 2
  decision_threshold: float = 0.5
  conflict_threshold: float = 0.5

  velocity_damping_half_life_s: float = 2.0
  ukf_alpha: float = 0.9
  ukf_beta: float = 2.0
  ukf_kappa: float = 0.0
  measurement_noise_floor: float = 1e-6
  measurement_noise_cap: float = 1e6
  covariance_condition_max: float = 1e12

  device: "cpu" | "cuda" = "cpu"
  limits: ResourceLimits
}
```

The machine-readable copy is
`11_SOFTWARE_ENGINEERING/runtime_defaults.json`. The JSON file and this table must
agree; the verification harness fails on a mismatch.

## Derived invariants

At startup:

```
particles_candidate       == particles_parent
particles_retained        == particles_parent        # initial profile = 512
max_persistent_particles  == particles_retained + 2 * particles_retained
assignment_work_cap       == particles_parent * assignment_cap
search_work_cap           == particles_parent * search_node_cap
```

If an invariant fails, startup fails with `CONFIG_INVARIANT`. It is not repaired
silently.

`max_working_memory_mb` is checked against the formula in
`05_PROBABILISTIC_INFERENCE/POPULATION_AND_BUDGETS.md`:

```
M_work = N_parent * (S_particle + assignment_cap * S_assignment)
       + N_candidate * S_particle
       + L * N_retained * S_particle
```

with `S_particle=8192`, `S_assignment=512`, `L=lag_epochs`. Initial profile
computes to about 144 MiB, under the 256 MiB cap.

## Hard bounds

| Key | Hard bound | On violation |
|---|---|---|
| `particles_parent` | `[1, 4096]`; initial profile exactly 512 | `CONFIG_BOUND` |
| `particles_retained` | `[1, 4096]`; initial profile exactly 512 | `CONFIG_BOUND` |
| `assignment_cap` | `[1, 1024]`; initial profile 64 | `CONFIG_BOUND` |
| `search_node_cap` | `[1, 1_000_000]`; initial profile 4096 | `CONFIG_BOUND` |
| `tail_tolerance` | `(0, 0.5]` | `CONFIG_BOUND` |
| `ess_fraction` | `(0, 1]` | `CONFIG_BOUND` |
| `mh_sweeps` | `[0, 16]`; initial profile 2 | `CONFIG_BOUND` |
| `lag_epochs` | `[1, 120]`; initial profile 30 | `CONFIG_BOUND` |
| `max_working_memory_mb` | `[64, 512]`; initial profile 256 | `CONFIG_BOUND` |
| `max_persistent_particles` | `[1, 12288]`; initial profile 1536 | `CONFIG_BOUND` |
| `ukf_alpha` | `[0.5176, 1.932]` for `β=2, κ=0` | `CONFIG_UKF_WEIGHT` |

`ukf_alpha` is restricted to the interval where the central covariance weight is
non-negative for `n=8, β=2, κ=0`; see `UKF_AND_CONTINUOUS_STATE.md`. A value
outside the interval is rejected at startup, not silently clamped.

## Rules

- Every limit has a default and a hard maximum.
- A value outside the hard maximum is a startup error, not a silent clamp.
- Config is versioned and hashed; a run records the hash.
- Model artifact ids are explicit, not "latest".
- Unknown keys are rejected in strict mode.
- `tail_tolerance` is a posterior-mass tolerance, not a log-weight tolerance.
- `assignment_cap` and `search_node_cap` are separate budgets; neither may be
  substituted for the other.
- `particles_parent`, `particles_candidate`, and `particles_retained` are
  separate fields but must satisfy the invariants above.

## Profiles

`dev.yaml`, `research.yaml`, `deploy.yaml` under `config/`; the profile is recorded
in the audit entry for every run. The initial profile values above are the
`deploy.yaml` defaults; `dev.yaml` may lower only `assignment_cap` and
`search_node_cap` and must record the change in the audit.
