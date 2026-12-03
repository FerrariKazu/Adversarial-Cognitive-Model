# Branch and Bound

**Status:** NORMATIVE · **Version:** 1.2

## 1. When B&B is used

Only for assignment masses containing a non-additive joint factor `J(a)` that
cannot be written as a sum of edge costs. Examples: a factor coupling two
detection-to-entity edges, a group factor spanning assignments, or a constraint
that couples births across detections.

Additive assignments are enumerated by Murty. A global assignment is enumerated
by exactly one algorithm (ADR-003). Mixed enumeration is forbidden because
residual bounds would double-count omitted mass.

## 2. Node and notation

- A node `p` is a partial assignment: a set of fixed detection edges, plus the
  remaining detections `R(p)` and unused entities `U(p)`.
- `C(p)` is the set of full assignments that extend `p` without changing a fixed
  edge. The children of `p` partition `C(p)`.
- `n(p) = |C(p)|`, the exact number of completions.
- `s(a)` is the unnormalized log mass of full assignment `a`; `Ω(a)=exp(s(a))`.
- `J(a)` is the joint factor; write `s(a)=s_add(a)+J(a)+const`.

The root is the empty partial assignment. A leaf is a full assignment.

## 3. Two different bounds

These are not interchangeable:

| Bound | Symbol | Direction | Used for |
|---|---|---|---|
| Optimization cost lower bound | `L_cost(p)` | `L_cost(p) ≤ min_{a∈C(p)} cost(a)` | best-first ordering, K-best pruning |
| Probability-mass upper bound | `U_sum(p)` | `U_sum(p) ≥ Σ_{a∈C(p)} Ω(a)` | residual omitted-mass certificate |

`L_cost` is a **lower** bound on cost. `U_sum` is an **upper** bound on
probability mass. A node may be cheap to complete but contain many completions;
its mass bound must include the count. A node may contain one high-mass completion
but have a poor cost bound; the two certificates answer different questions.

## 4. Admissible mass bound

For a node `p`, let:

- `UB_add(p)` be an upper bound on the additive log mass over all completions;
- `UB_J(p)` be an upper bound on `J(a)` over all completions;
- `n(p)` be the exact completion count.

Then:

```
U_max(p) = exp(UB_add(p) + UB_J(p) + const)
U_sum(p) = n(p) * U_max(p)
```

`U_sum(p)` is admissible:

```
∀a∈C(p): s(a) ≤ UB_add(p) + UB_J(p) + const
⇒ Ω(a) ≤ U_max(p)
⇒ Σ_{a∈C(p)} Ω(a) ≤ n(p) U_max(p) = U_sum(p).
```

The completion count is exact for the remaining subproblem:

```
n(p) = Σ_{q=0..min(M_rem,N_unused)}
         C(M_rem,q) (N_unused)_q 2^{(M_rem-q)}
```

where `M_rem=|R(p)|`, `N_unused=|U(p)|`, and birth/clutter slots remain private.
If `M_rem=0`, `n(p)=1`.

`UB_add(p)` can be obtained by a max-weight assignment relaxation on the residual
matrix, or by the cheaper bound

```
UB_add(p) = fixed additive mass
          + Σ_{i∈R(p)} max( max_{j∈U(p)} ℓ(i,j), ℓ_birth(i), ℓ_clutter(i) )
```

which ignores one-to-one conflicts among remaining rows and is therefore
admissible (possibly loose). `UB_J(p)` must be supplied by the joint factor. If no
finite `UB_J(p)` exists, B&B cannot certify the residual: return `INCOMPLETE` with
`reason=NO_ADMISSIBLE_BOUND`.

The optimization lower bound is then:

```
L_cost(p) = - (UB_add(p) + UB_J(p) + const)
```

i.e. the negative of the mass upper bound in log space. This is a valid cost lower
bound, but it is **not** the residual certificate; use `U_sum` for mass.

## 5. Search

- Best-first priority queue keyed by `(L_cost, depth, signature)`.
- Expand the node with the smallest `L_cost`.
- Branch on the next unassigned detection over its feasible destinations
  (entity, private birth, private clutter).
- Each child fixes one destination; the children's completion sets are disjoint
  and their union is the parent's.
- A leaf is a complete assignment. Insert it into the K-best list.
- Stop when `K` leaves are found and the queue's residual certificate is within
  tolerance, or when the search-node cap is reached.
- Zero-mass leaves count toward structural K. A zero-mass child may be closed
  only once K is filled by strictly positive mass and the zero branch cannot
  enter the top-K. Before that, expand it so the structural top-K is not
  silently short-filled. Equal zero-mass ties are resolved canonically.

Pruning is allowed only with accounting:

- if a node is pruned because its mass bound is below a configured floor, add
  `U_sum(p)` to `R_closed` and do not expand it;
- if a node is pruned for optimization reasons, its mass must still be added to
  `R_closed`;
- never drop a node without adding its bound to either `Z_enum` or `R_closed`.

## 6. Disjoint frontier and final residual

Let `F` be the set of unexpanded nodes at termination, and `P_closed` the set of
pruned/closed nodes. The enumerated leaves, `F`, and `P_closed` are pairwise
disjoint in the assignment space.

```
R_frontier = Σ_{p∈F} U_sum(p)
R_closed   = Σ_{p∈P_closed} U_sum(p)
R_ub       = R_frontier + R_closed
Z_enum     = B + Σ_{a enumerated} Ω(a)
ε_tail     ≤ R_ub / (Z_enum + R_ub)
```

If `F` and `P_closed` are empty, `R_ub=0` and `ε_tail=0`. If any node has no
admissible mass bound, the certificate is unavailable: `INCOMPLETE`, bound null.

Zero-mass frontier or closed nodes contribute `U_sum=0`. They do not establish
structural enumeration completeness: `exhaustive=false` remains correct when
such nodes are omitted, while `complete=true` may still be established by a zero
posterior residual. This is the structural-versus-posterior distinction in the
v1.2 contract.

The bound covers **all omitted assignments**, not just the current best omitted
one. Summing `U_sum` over the disjoint frontier is what makes this a mass bound;
using only `U_max` (one assignment) would undercount a frontier with many
completions.

## 7. Budgets

- `assignment_cap=64`: maximum unique assignments returned per particle.
- `search_node_cap=4096`: maximum B&B nodes expanded per particle.
- `tail_tolerance=1e-4`: posterior mass tolerance for `ε_tail`.

Exceeding `search_node_cap` yields `INCOMPLETE/BUDGET`; it does not yield a
fabricated tail bound. `assignment_cap` and `search_node_cap` are independent
counters and are reported separately.

## 8. Determinism

- Tie-break by `(L_cost, depth, assignment signature)`.
- Floating-point comparisons use `1e-12` relative tolerance.
- The priority queue is stable for equal keys.
- The frontier is enumerated in canonical signature order before summing, so the
  bound is reproducible bit-for-bit for the same inputs.

## 9. Validation obligations

`14_VALIDATION/harness/bb_residual_check.py` must demonstrate, on exhaustive small
problems:

1. every enumerated leaf is a valid assignment;
2. `R_ub` is at least the exact omitted mass computed by the oracle;
3. `ε_tail` is at least the exact omitted posterior mass;
4. the frontier nodes are disjoint and their union plus enumerated leaves covers
   the full assignment space;
5. `R_closed` is included when pruning is enabled;
6. an absent joint upper bound produces `NO_ADMISSIBLE_BOUND`, not a numeric
   fallback.

The oracle uses a separate brute-force enumerator and does not reuse the B&B cost
or bound function.
