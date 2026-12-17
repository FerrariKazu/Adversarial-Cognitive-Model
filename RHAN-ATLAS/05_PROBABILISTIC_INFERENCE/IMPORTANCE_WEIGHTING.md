# Importance Weighting

**Status:** NORMATIVE · **Version:** 1.2 (ADR-017 Option A frozen, 2026-12-04)

## 1. One target, one proposal

For parent particle `k` at epoch `t`, let:

- `T_k` be its active entity set;
- `a` be a sampled assignment;
- `x` be the continuous state (existing entities and births);
- `c` be the categorical state;
- `Γ` be the existence/birth/death history;
- `m_d` be the detector mark (score/existence channel) for detection `d`;
- `z_d` be the geometry measurement (box/mask channel);
- `E_g` be a proposition-scoped evidence group;
- `R_t` be the dependence relation set;
- `M_t` be the factor/calibration model context.

The **target** is:

```
π_k(a,x,c,Γ) =
    p(a | T_k)                                  assignment prior
  × p(x | x_{t-1}, a)                           transition or birth prior
  × p(c | c_{t-1})                              categorical transition
  × p(Γ | Γ_{t-1})                              existence/birth/death prior
  × p_det(m_1..m_M | S_k, a)                    detector-mark channel
  × ∏_{d associated or birth} p_geom(z_d | x_e) geometry channel
  × ∏_{d clutter} p_clutter(z_d)                clutter-geometry channel
  × ∏_g φ_g(E_g | x_scope(g), M_g, R_t)         proposition channels
```

The **proposal** is:

```
q_k(a,x,c,Γ) = q_a(a) × q_x(x | x_{t-1}, a) × q_c(c | c_{t-1}) × q_Γ(Γ | Γ_{t-1})
```

Under the frozen posterior contract `q_Γ(Γ | Γ_{t-1}) = p(Γ | Γ_{t-1})`, so the
existence/birth/death term cancels exactly (see §2).

The operational profile uses the **posterior assignment proposal** (frozen by
ADR-017, Option A) combined with the bootstrap proposal for the continuous and
categorical blocks:

```
q_x(x | x_{t-1}, a) = p(x | x_{t-1}, a)              for existing entities
q_x(x | birth)      = p_birth(x)                      for births
q_c(c | c_{t-1})    = p(c | c_{t-1})
q_a(a)              = p(a | T_k) p(z | a) / Z        for enumerated assignments
```

where `Z = sum_a p(a | T_k) p(z | a)` over the `K_actual` enumerated
assignments.  The assignment is sampled from its normalized posterior, so the
proposal cancels the assignment prior and the measurement channels, leaving the
marginal observation likelihood `Z` in the weight (see §2).  There is no
`1 / K_actual` uniform proposal and no `+log K_actual` correction in this
profile.

`K_actual` is the number of unique structural assignments actually enumerated
for this parent (at most `assignment_cap=64`), including zero-mass structural
assignments when the canonical top-K reaches them. If `K_actual=0`, `a` is the
empty assignment and `q_a=1`.

## 2. The weight equation

The single importance-weight equation is:

```
log w_t^{(k)} = log w_{t-1}^{(k)}
            + log π_k(a,x,c,Γ)
            - log q_k(a,x,c)
```

Under the posterior assignment proposal the `a`, `x`, `c`, and `Γ` terms cancel:
`q_a(a) = p(a | T_k) p(z | a) / Z` gives `π_a / q_a = Z` for the assignment
block, and the bootstrap proposal makes `q_x = p(x | ...)` and
`q_c = p(c | ...)` so the continuous and categorical transition terms cancel,
and `q_Γ = p(Γ | Γ_{t-1})` so the existence/birth/death term cancels.  The
surviving increment is therefore the marginal observation likelihood plus the
proposition factors:

```
log w_t^{(k)} = log w_{t-1}^{(k)}
            + log Z
            + Σ_g log φ_g(E_g | x_scope(g), M_g, R_t)
```

where `log Z = logsumexp_a [ log p(a | T_k) + log p_det + Σ log p_geom/clutter ]`
over the enumerated assignments.  There is **no** standalone
`+ log p(Γ_t | Γ_{t-1})` term (it cancels under this contract) and **no**
`+ log K_actual` correction.  This is the only active mechanism. There is no
"sample proportional to target" variant, no residual-weight variant, and no
per-factor normalization in the same epoch.

The normative equation in §1's target/proposal form is consistent with this:
the `x`, `c`, and `Γ` terms appear in both π and q and cancel; only `log Z`
and the proposition factors survive.

If a future non-bootstrap proposal is introduced, it must use the full target /
proposal ratio and a new ADR. It may not be mixed with the bootstrap equation in
one run.

## 3. Measurement-channel separation

Each measurement component is used by exactly one target term:

| Component | Target term | Must not appear in |
|---|---|---|
| Detector score / existence mark `m_d` | `p_det` | geometry, factors, assignment prior |
| Box/mask geometry of an associated or birth detection | `p_geom` | `p_det`, factors, clutter term |
| Geometry of a clutter detection | `p_clutter` | `p_geom`, factors |
| Category/color/visibility/relation likelihood | one `φ_g` | `p_det`, `p_geom`, `p_clutter` |
| Birth/clutter/association label | `p(a|T_k)` | `p_det`, `p_geom`, factors |

Consequences:

1. A detection contributes its detector mark once, through `p_det`.
2. Its geometry contributes once: either `p_geom` (associated/birth) or
   `p_clutter` (clutter), never both.
3. A proposition-specific factor cannot reuse the box/mask geometry or the
   detector score. If a factor's likelihood is a function of geometry, geometry
   must be moved into `p_geom` and removed from the factor.
4. A dependent evidence group contributes one joint `φ_g`, not one marginal per
   member.
5. An exact duplicate observation contributes no factor and no second detector
   mark.
6. A certified neutral factor contributes exactly zero.
7. A factor whose `factor_id` is already in the applied ledger is skipped.

## 4. Normalization

Normalize once over the complete epoch batch:

```
log Z = logsumexp_k(log w_t^{(k)})
w_t^{(k)} = exp(log w_t^{(k)} - log Z)
```

Do not normalize between factors, between assignment candidates, or between
particles inside a parent. A factor is applied once per belief version.

## 5. Numerical policy

All weights are `float64` log space. `logsumexp` uses a max shift. Weights below
`log(1e-300)` relative to the maximum are floored only for storage; the floor is
recorded in the audit and is never used to claim a mass bound.

## 6. ESS and depletion

For normalized weights:

```
ESS = 1 / Σ_k (w_t^{(k)})²,   1 ≤ ESS ≤ N.
```

- `ESS < 0.5 N` triggers one systematic resampling after the batch.
- `ESS <= 1 + 1e-9`, or all weights `-inf`, is `PARTICLE_DEPLETION`.
- `ESS < 1` is impossible for normalized weights; if observed, it is a
  `NUMERICAL` failure, not depletion.
- `ESS > N` is also impossible; it is `NUMERICAL`.
- Diversity is reported separately by `unique_discrete_histories` and
  `diversity_status`; low diversity is not automatically depletion.

## 7. Accounting invariants

- `Σ_k w_t^{(k)} = 1` within `1e-12` after normalization.
- The log-weight increment equals the sum of the applied channel terms minus the
  proposal correction, as recorded in the audit.
- No channel term appears twice for the same `(factor_id, belief_version)` or
  `(observation_id, channel)`.
- Under the frozen posterior contract there is **no** `log K_actual` (or
  `log N_max`) correction; the assignment contribution is `log Z`.  The
  `k_actual` field of `WeightTerms` is `1` in this profile (see
  `rhan_atlas/inference/weights.py` and ADR-017).
- The assignment tail bound is reported separately and is not folded into the
  particle weight.
