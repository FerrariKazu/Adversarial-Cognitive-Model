# Joint Probability Model

**Status:** NORMATIVE · **Version:** 1.0

## Notation

| Symbol | Meaning |
|---|---|
| `t ∈ {1..T}` | observation epoch |
| `S_t` | world state at epoch t |
| `O_t` | observation set at epoch t |
| `A_t` | global association (detections ↔ entities, births, clutter) |
| `ξ_{e,t} ∈ {0,1}` | entity existence inside a particle |
| `x_{e,t} ∈ R^8` | image-plane geometry/motion |
| `c_{e,t}` | categorical attributes |
| `R_g` | evidence-dependence relation |
| `M_g` | factor model/calibration context |
| `θ` | learned parameters |

## Factorization

```
p(S_{1:T}, A_{1:T}, O_{1:T})
 = p(S_1) ∏_{t=2..T} p_θ(S_t | S_{t-1})
   ∏_t p_θ(A_t | S_t)
   ∏_t p_θ(O_t | S_t, A_t, R_t, M_t)
```

The observation term is **not** a product of independent per-image likelihoods when
`R_t` contains a verified dependence relation. It is then a joint group likelihood:

```
p(O_t | S_t, A_t, R_t, M_t) = ∏_{g ∈ independent groups} φ_g(S_t)
```

where a dependent group is one factor with a joint likelihood, not a product.

## State

```
S_t = { (e, ξ_{e,t}, x_{e,t}, c_{e,t}, visibility_{e,t}) }
      ∪ Q_t (scene relations)
      ∪ Events_t
```

Scene relations `Q` are part of the world state. Evidence dependence `R` is part
of the **observation model**, not the world state. This prevents a capture
relationship from being mistaken for a physical relationship.

## Particle approximation

```
p(S_t | O_{1:t}) ≈ Σ_{k=1..N} w_t^{(k)} δ_{S_t^{(k)}}
```

Conditional on particle `k`'s discrete hypotheses, continuous states are
Gaussian per entity and categorical states are exact categorical distributions:

```
p(x_{e,t} | ξ^{(k)}, d^{(k)}, O_{1:t}) ≈ N(m_{e,t}^{(k)}, P_{e,t}^{(k)})
p(c_{e,t} | ξ^{(k)}, d^{(k)}, O_{1:t})   = Cat(π_{e,t}^{(k)})
```

This is the Rao-Blackwellization. It does **not** preserve arbitrary cross-entity
continuous covariance.

## Assumptions (explicit)

1. Markov state transition given the previous state.
2. Conditional independence of observations given state, association, dependence
   relations, and model context.
3. Per-entity Gaussian factorization of continuous state.
4. Known maximum number of entities per particle.
5. Association is conditionally independent across epochs given state.
6. Detection/clutter process parameters are known or calibrated.

Each assumption has a failure mode in `APPROXIMATION_AND_FAILURE_SEMANTICS.md`.
