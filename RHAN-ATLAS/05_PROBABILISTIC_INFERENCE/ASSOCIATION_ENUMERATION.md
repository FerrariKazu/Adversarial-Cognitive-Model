# Association Enumeration

**Status:** NORMATIVE · **Version:** 1.2

## Assignment space

For a particle with `N` active entities and `M` detections, an assignment maps
each detection to exactly one of: an active entity, its own private birth slot, or
its own private clutter slot. Each entity receives at most one detection; birth
and clutter slots are private and receive at most one detection.

The count is unchanged:

```
N_max = Σ_{q=0..min(M,N)} C(M,q) (N)_q 2^{(M-q)}
```

The square-matrix construction, dummy rows, worked examples, and missed-detection
baseline are in `MURTY_ASSIGNMENT.md`. The matrix has `R=N+2M` rows and columns.
Dummy rows absorb unused columns and are projected away; they are not separate
hypotheses.

## Partition of the space

- **Additive single-camera assignments** (mass decomposes over edges): enumerated
  with Murty's k-best algorithm over the Hungarian relaxation.
- **Non-additive joint factors** (a factor depends on two or more edges): enumerated
  with best-first branch-and-bound.

The two enumerated sets must be disjoint. A joint factor that can be represented
additively is moved to the additive set; otherwise it is excluded from Murty and
handled by B&B. The global residual bound is computed over the union with disjoint
weights. See ADR-003.

## Enumeration contract

```
enumerate(particle, assignment_cap, tail_tolerance, search_node_cap)
  -> EnumerationResult {
       assignments[], log_weights[], n_max, tail_bound, complete,
       assignments_evaluated, search_nodes_expanded, stop_reason
     }
```

- `assignment_cap=64` limits unique assignments retained per particle.
- `search_node_cap=4096` limits B&B nodes expanded per particle. It is not an
  assignment count.
- `tail_tolerance=1e-4` is a **posterior mass** tolerance, not a log-weight
  tolerance.
- `complete=false` when the cap or search budget is reached before
  `tail_bound ≤ tail_tolerance`. The result is usable but must produce
  `INCOMPLETE` with `reason=ASSIGNMENT_TAIL` or `reason=BUDGET` as appropriate.

## Assignment selection

The operational mechanism is **uniform sampling over the enumerated set**, not
top-K retention:

1. enumerate at most `K_enum = assignment_cap` unique assignments in descending
   target mass;
2. if `K_actual = 0`, use the empty assignment with `q_a=1`;
3. otherwise sample exactly one assignment with
   `q_a(a) = 1 / K_actual` from the dedicated RNG stream;
4. carry `-log q_a(a) = log K_actual` in the importance weight.

The sampled assignment is a proposal draw. The target still contains
`p(a|T)` and the observation likelihood; the uniform proposal correction is not
an extra likelihood. No top-K child population is created.

## Zero-mass and structural top-K contract (v1.2)

The source text did not explicitly state whether zero-mass structural assignments
count toward `K`. This operational clarification adopts the reading required by
the exact oracle and the Murty validation obligation: the top-K is **structural**.

- **Structurally feasible** means a valid detection projection in the `N_max`
  space, independent of whether its evaluated mass is finite or `-inf`.
- **Top-K** means the first K structurally feasible assignments in canonical
  order: descending `log_weight`, then ascending `(existence, choices)` signature.
  Zero-mass assignments therefore follow all positive-mass assignments and are
  included when K reaches them.
- `assignment_cap` caps structural retained assignments, not only positive-support
  assignments. Ties at the K boundary are fully enumerated before the retained
  set is settled.
- B&B may close zero-mass branches only when K is already filled by strictly
  positive mass. Otherwise it expands them until K is filled, so it does not
  silently return fewer than K structural hypotheses.
- `exhaustive` means **structural enumeration completeness**. `complete` means
  the omitted **posterior mass** is within `tail_tolerance`; it does not imply
  that every zero-mass structural assignment was retained. `posterior_status`
  is `EXACT` only when both hold, `CERTIFIED_TAIL` when posterior mass is
  certified but structural enumeration may be incomplete, and `INCOMPLETE`
  otherwise.
- A zero posterior residual can establish posterior-mass completeness without
  structural completeness. Conversely, retaining zero-mass assignments does not
  by itself establish a normalized posterior.
- For an entirely impossible space, `map_assignment` is `None`. If structural
  enumeration is complete, `log_partition=-inf` and all assignment
  probabilities are `0.0` (an exact zero measure); if structural enumeration is
  incomplete, `log_partition=None` and no normalized posterior is claimed.

This is an operational contract, not a recovered historical source statement.

## Exact oracle

For `N ≤ 3, M ≤ 4`, enumerate all valid assignments by brute force and compare
log weights and the tail bound to the optimized implementation (tolerance
`1e-10`). The oracle must use the same matrix semantics, including private
birth/clutter slots and dummy projections.

## Failure semantics

| Condition | Result |
|---|---|
| `K_actual < N_max` and no `Ω_{K+1}` | `INCOMPLETE/ASSIGNMENT_TAIL`, bound null |
| `tail_bound > tail_tolerance` at cap | `INCOMPLETE/ASSIGNMENT_TAIL` |
| B&B node cap reached | `INCOMPLETE/BUDGET` |
| No admissible B&B bound | `INCOMPLETE/NO_ADMISSIBLE_BOUND` |
| Matrix construction invalid | `FAILED/NUMERICAL`, no fallback assignment |
