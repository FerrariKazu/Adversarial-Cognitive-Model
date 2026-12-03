# Exact Enumeration Oracle

**Status:** NORMATIVE · **Version:** 1.0

## Purpose

Independent reference for small FL-RBPF problems: all assignments, all discrete
states, exact weights, exact posterior.

## Scope

`N ≤ 3` entities, `M ≤ 4` detections, binary existence, 8-D Gaussian continuous
state (for UKF comparison use a linear-Gaussian special case with a Kalman
reference).

## Algorithm

1. Enumerate all existence vectors `ξ ∈ {0,1}^N`.
2. For each, enumerate every valid assignment by recursion over detections
   (entity/birth/clutter), enforcing one-to-one entity use.
3. Compute the exact log weight from the same factor definitions, independently
   coded.
4. Normalize with `logsumexp`.
5. For continuous state, run a Kalman filter (linear model) as the reference.

## Contract

```
oracle(problem) -> {
  assignments[], log_weights[], posterior_xi, posterior_assignment,
  continuous_posterior (linear case), n_assignments, hash
}
```

## Tests

- Compare optimized enumerator log weights to oracle within `1e-10`.
- Compare normalized posterior within `1e-9`.
- Compare `N_max` formula to brute-force count for all `N≤3, M≤4`.
- Perturb an input and confirm both change consistently.

## Prohibitions

- Do not reuse the optimized cost function.
- Do not fit the oracle to the optimized output.
- Do not use the oracle as a training target outside the stated small scope.

## Wave 0.2 implementation (2026-11-26)

The executable reference lives at `rhan_atlas/verification/oracle.py`. It is a
standard-library-only implementation and does not import any production
enumerator, filter, UKF, SciPy, or NumPy routine.

### Input contract

`oracle(problem)` accepts a mapping (or an object with `__dict__`). The canonical
keys are:

| Key | Meaning |
|---|---|
| `n_entities`, `n_detections` | `N` and `M` for the brute-force space |
| `entity_ids`, `detection_ids` | optional stable labels; defaults `e0...`, `d0...` |
| `association_log_masses` | optional `M x N` log edge mass; missing entries default to `0.0` |
| `association_costs` / `costs` | optional `M x N` costs; converted by `log_mass = -cost` |
| `association_weights` / `edge_weights` | optional positive `M x N` masses; converted by `log_mass = log(weight)` |
| `birth_log_masses`, `clutter_log_masses` | optional length-`M` vectors or scalars |
| `birth_costs`, `clutter_costs` | optional costs, converted by `log_mass = -cost` |
| `birth_weights`, `clutter_weights` | optional positive masses, converted by `log_mass = log(weight)` |
| `entity_allowed` | optional `M x N` boolean feasibility mask |
| `birth_allowed`, `clutter_allowed` | optional length-`M` boolean feasibility masks |
| `base_log_mass` | optional additive constant |
| `existence` | optional fixed boolean vector; default all entities active |
| `enumerate_existence` | optional bool; enumerate all `2^N` existence vectors |
| `existence_prior` | optional per-entity existence probabilities or log probabilities |
| `joint_factors` | optional list of callables or mapping providers for non-additive factors |

Matrices may be supplied as `M x N` or `N x M`; the canonical internal form is
`M x N` (rows are detections). A problem exceeding the configured limits raises
`OracleResourceLimitError`, not a silent truncation.

### Enumeration semantics

For each active entity set the oracle recurses over detections `i=0..M-1` and
chooses exactly one of:

1. `B_i` — the private birth slot for detection `i`;
2. `C_i` — the private clutter slot for detection `i`;
3. `E_j` — an active entity not already used by an earlier detection.

This produces exactly the `N_max(M, N_active)` distinct detection projections.
Dummy rows are not enumerated because they have no detection projection; this is
the same projection/deduplication rule as the Murty matrix. The oracle records a
canonical choice tuple per assignment and asserts uniqueness internally by
construction. With `enumerate_existence=true`, the `2^N` existence vectors are
the outer loop and assignments for each vector are kept distinct.

### Exact log weight

For one assignment `a`:

```
log w(a) = base_log_mass
         + sum_i edge_log_mass(i, choice_i)
         + sum_f joint_log_mass_f(a)
         + existence_log_mass(xi)
```

`edge_log_mass` is the supplied association/birth/clutter log mass. It is applied
exactly once per detection. A joint factor is consulted once per assignment and
its value is added once; the oracle does not multiply marginal factors from a
dependent group. Dependent groups must therefore be supplied as one joint factor,
consistent with `JOINT_PROBABILITY_MODEL.md` and `IMPORTANCE_WEIGHTING.md`.

Every assignment exposes `factor_contributions` with separate `edges`, `joint`,
`existence`, `base`, and `total` entries. The total must equal `log_weight`.

### Normalization and posterior

`log_partition = logsumexp(log_weights)` uses a max shift. The result contains:

- `log_weights` (unnormalized log masses);
- `log_partition`, `partition`;
- `normalized_log_weights`, `probabilities`;
- `posterior_assignment` / `posterior_assignments` (the normalized assignment
  distribution);
- `map_assignment`, `map_index`, `map_log_weight`;
- `marginals` with per-assignment, per-detection, and missed-entity marginals;
- `existence_posterior`, `posterior_xi`, and entity existence marginals when
  existence is enumerated;
- `factor_contributions` per assignment;
- `hash` (SHA-256 of the canonical assignment/log-weight payload);
- `enumeration` metadata and enforced `limits`.

Tie-breaking is deterministic: assignments are sorted by descending
`log_weight`, then by the canonical `(existence, choices)` tuple. The MAP is the
first finite maximum in that order. If every assignment has `-inf` log mass, the
partition is `-inf`, probabilities are `0.0`, and the MAP is `null`.

### Resource limits

Default limits are `N <= 3`, `M <= 4`. They are explicit constructor arguments
(`ExactEnumerationOracle(max_entities, max_detections)`) and are reported in the
result. The oracle never applies `assignment_cap`; its output is exhaustive or it
raises. A resource-limit rejection is not represented as a partial enumeration.

### Known limitations

- Continuous-state posterior and Kalman reference are not implemented; the
  result reports `continuous_posterior_status = "UNSUPPORTED"`.
- Joint-factor providers are Python callables or simple value mappings; the
  oracle does not infer a factor model from raw observations.
- Existence enumeration is optional and off by default so that the assignment
  count matches the active-entity `N_max` in the Murty specification.
