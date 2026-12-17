# Murty Assignment

**Status:** NORMATIVE · **Version:** 1.2

## 1. Assignment variables

For one particle with `N` active entities and `M` detections:

- each detection `D_i` is assigned to exactly one of
  - an active entity `E_j`, `j=1..N`;
  - its own private birth slot `B_i`;
  - its own private clutter slot `C_i`;
- an entity receives at most one detection;
- a birth slot receives at most one detection; `B_i` is usable only by `D_i`;
- a clutter slot receives at most one detection; `C_i` is usable only by `D_i`.

A birth slot is a *new identity* created for that detection. It is not a shared
"birth entity" column. Two simultaneous births therefore use two different slots
and are two distinct new identities. A clutter slot is a private non-entity
explanation for that detection.

`M=0` is legal: no detection row exists, the matrix reduces to the dummy block,
and the single assignment has no births, no clutter, and no observed entity.

## 2. Square cost matrix

Let

```
R = N + 2M.
```

Build an `R x R` matrix with:

| Rows | Count | Meaning |
|---|---:|---|
| `D_i` | `M` | detection rows |
| `Δ_r` | `N + M` | dummy rows |

| Columns | Count | Meaning |
|---|---:|---|
| `E_j` | `N` | active entity columns |
| `B_i` | `M` | private birth columns, one per detection |
| `C_i` | `M` | private clutter columns, one per detection |

The dimensions are equal by construction:

```
M + (N + M) = N + 2M = N + M + M.
```

Finite entries:

```
D_i -> E_j     any j         cost c(i,j)      (association edge)
D_i -> B_i     own slot      cost c_birth(i)
D_i -> C_i     own slot      cost c_clutter(i)
Δ_r -> E_j     any j         0                (entity not detected)
Δ_r -> B_i     any i         0                (birth slot unused)
Δ_r -> C_i     any i         0                (clutter slot unused)
```

All other entries are invalid. Invalid entries are encoded as
`BIG = 1e12`, and any Hungarian solution containing an edge
`>= BIG/2` is rejected. `BIG` is not a probability and must never be
reported as a cost.

`c(i,j)`, `c_birth(i)`, and `c_clutter(i)` are the negative logarithms of the
edge-local unnormalized assignment mass. They include the assignment prior
(birth/clutter/association) and any edge-local observation term. A joint factor
that depends on two or more edges is **not** placed in this matrix; it is handled
by branch-and-bound (ADR-003).

### Why the dummy rows are necessary

Hungarian requires a square matrix and a perfect matching. The `N + M` dummy rows
absorb columns that are not selected by a detection:

- a dummy row on `E_j` means entity `j` was not detected;
- a dummy row on `B_i` means detection `i` was not a birth;
- a dummy row on `C_i` means detection `i` was not clutter.

Dummy rows are **not** distinct hypotheses. After solving, project the matching
onto detection rows and deduplicate by that projection. Different permutations of
dummy rows that produce the same detection assignment are one assignment, not
several. `N_max` counts detection projections, never dummy permutations.

### Missed-detection baseline

The dummy-to-entity cost is exactly `0` in the initial profile. This is the
accepted missed-detection baseline: an active entity that receives no detection
is represented by a dummy row at zero assignment cost. A calibrated
missed-detection cost may be added later only as an explicit, versioned edge cost;
it may not be inserted silently into the dummy block. The baseline changes neither
the assignment count nor the dummy-row construction.

## 3. Accepted assignment count

The number of distinct detection projections is unchanged:

```
N_max(N,M) = Σ_{q=0..min(M,N)} C(M,q) (N)_q 2^{(M-q)}
```

Derivation:

1. choose `q` detections to associate: `C(M,q)`;
2. injectively map them to `q` distinct entities: `(N)_q`;
3. each of the remaining `M-q` detections independently chooses its private
   birth slot or its private clutter slot: `2^{(M-q)}`.

The matrix in section 2 generates exactly this set. A perfect matching selects
one column for every detection row. If it selects `q` entity columns, those
columns are distinct (one-to-one), giving `(N)_q` injections. Every remaining
detection selects its own `B_i` or `C_i`, giving `2^{(M-q)}`. Conversely, every
term in the sum extends to a perfect matching by assigning the unused columns to
dummy rows. The two sets are therefore in bijection.

Examples:

| `N` | `M` | `N_max` |
|---:|---:|---:|
| 1 | 2 | 8 |
| 2 | 1 | 4 |
| 2 | 2 | 14 |
| 2 | 3 | 44 |
| 0 | 2 | 4 |
| 2 | 0 | 1 |

## 4. Worked matrix: `M=2`, `N=1`

`R = 1 + 4 = 5`. Rows `D_1,D_2,Δ_1,Δ_2,Δ_3`; columns
`E_1,B_1,B_2,C_1,C_2`. Costs below; `∞` is invalid.

| | `E_1` | `B_1` | `B_2` | `C_1` | `C_2` |
|---|---:|---:|---:|---:|---:|
| `D_1` | 1 | 2 | ∞ | 3 | ∞ |
| `D_2` | 1 | ∞ | 2 | ∞ | 3 |
| `Δ_1` | 0 | 0 | 0 | 0 | 0 |
| `Δ_2` | 0 | 0 | 0 | 0 | 0 |
| `Δ_3` | 0 | 0 | 0 | 0 | 0 |

The eight detection projections and their costs are:

| # | `D_1` | `D_2` | Cost |
|---:|---|---|---:|
| 1 | `E_1` | `B_2` | 3 |
| 2 | `E_1` | `C_2` | 4 |
| 3 | `B_1` | `E_1` | 3 |
| 4 | `B_1` | `B_2` | 4 |
| 5 | `B_1` | `C_2` | 5 |
| 6 | `C_1` | `E_1` | 4 |
| 7 | `C_1` | `B_2` | 5 |
| 8 | `C_1` | `C_2` | 6 |

`N_max = 2^2 + C(2,1)(1)_1 2^1 = 4 + 4 = 8`. The Hungarian optimum is cost 3,
attained by rows 1 and 3. The two optima are distinct assignments and both must
be returned before any higher-cost assignment.

## 5. Worked matrix: `M=1`, `N=2`

`R = 2 + 2 = 4`. Rows `D_1,Δ_1,Δ_2,Δ_3`; columns
`E_1,E_2,B_1,C_1`.

| | `E_1` | `E_2` | `B_1` | `C_1` |
|---|---:|---:|---:|---:|
| `D_1` | 1 | 2 | 3 | 4 |
| `Δ_1` | 0 | 0 | 0 | 0 |
| `Δ_2` | 0 | 0 | 0 | 0 |
| `Δ_3` | 0 | 0 | 0 | 0 |

The four assignments are `D_1->E_1` (1), `D_1->E_2` (2), `D_1->B_1` (3), and
`D_1->C_1` (4). The count is
`2^1 + C(1,1)(2)_1 2^0 = 2 + 2 = 4`. With `N=2` and `M=1`, the unused entity
is represented by a dummy row; it is not a fifth assignment.

## 6. Hungarian and Murty interface

```
build_matrix(particle, detections, edge_costs) -> C, row_map, col_map
solve_hungarian(C) -> permutation, cost
project(permutation, row_map, col_map) -> Assignment
```

`row_map` and `col_map` are explicit; no coordinate may be inferred from an
integer offset. The projection:

1. take only rows `D_i`;
2. map each selected column to `E_j`, `B_i`, or `C_i`;
3. reject any invalid/BIG edge;
4. emit `Assignment{detection_to_entity, births, clutter, missed_entities}`;
5. deduplicate by the detection projection.

Murty k-best:

- priority queue of subproblems;
- a subproblem is `(forced_edges, forbidden_edges)`;
- pop the lowest-cost solution;
- partition it by forbidding its edges one at a time (Murty partition);
- solve each child by Hungarian;
- deduplicate by detection projection;
- stop at `K`, when the queue empties, or when the residual tolerance is met.

Tie-breaking is lexicographic by `(cost, detection projection)` after the
projection, not by dummy-row order. This is required for determinism and for
matching the exact oracle's canonical ordering.

## 7. Residual mass bound

Let `Ω_j = exp(s_j)` be the unnormalized mass of the `j`-th best unique
assignment, sorted descending, and let `B >= 0` be the particle baseline constant
(if one is used). After enumerating `K` unique assignments:

```
Z_enum = B + Σ_{j=1..K} Ω_j
R_ub   = (N_max - K) * Ω_{K+1}
ε_tail ≤ R_ub / (Z_enum + R_ub)
```

Validity: all omitted assignments have mass at most `Ω_{K+1}`, and there are
`N_max - K` of them. Therefore the omitted mass is at most `R_ub`. The posterior
mass bound follows by dividing omitted mass by total mass, which is at least
`Z_enum`.

In log space:

```
log R_ub = log(N_max - K) + ω_{K+1}
log ε_tail = log R_ub - logaddexp(log Z_enum, log R_ub)
```

If `K = N_max`, set `R_ub = 0` and `ε_tail = 0`. If `K < N_max` but
`Ω_{K+1}` is unavailable because the queue was exhausted or the search budget
stopped, no finite bound exists: return `INCOMPLETE` with
`reason=ASSIGNMENT_TAIL` and `assignment_tail_bound=null`. Do not substitute
zero.

The bound is conditional on the particle, on the enumerated assignment space,
and on the edge costs being correct. It is an **assignment-truncation** bound.
It is not a particle Monte Carlo error bound and not a model-correctness claim.

`K` and `N_max` count structural assignments, including zero-mass (`-inf`)
assignments. If `Ω_{K+1}=-inf`, the residual-mass bound is `0` even when
`K<N_max`; this certifies posterior-mass completeness but does not imply
structural enumeration completeness. See the v1.2 zero-mass contract in
`ASSOCIATION_ENUMERATION.md`.

## 8. Budget interaction

`assignment_cap=64` is the maximum number of unique assignments retained per
particle. `search_node_cap=4096` is a **separate** branch-and-bound node budget;
it is not an assignment count. Exceeding `search_node_cap` produces
`INCOMPLETE/BUDGET`, not `ASSIGNMENT_TAIL`, because no assignment-mass bound was
completed.

## 9. Validation obligations

- Matrix dimensions and count agree with brute force for all `N≤3, M≤4`.
- Hungarian optimum agrees with brute-force minimum.
- Murty's first `K` projections agree with the exact oracle's sorted assignments.
- Every projection is one-to-one on entities; each birth/clutter slot is private.
- Dummy permutations do not create duplicate assignments.
- `ε_tail` is non-negative and monotone non-increasing in `K`.
- `R_ub` covers the actual omitted mass on the oracle cases.
- Deterministic ordering across repeated runs and input permutations.

Harness: `14_VALIDATION/harness/murty_oracle_check.py`.
