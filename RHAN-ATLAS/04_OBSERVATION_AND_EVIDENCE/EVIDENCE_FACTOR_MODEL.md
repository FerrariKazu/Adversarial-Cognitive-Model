# Evidence Factor Model

**Status:** NORMATIVE · **Version:** 1.0

A factor is a proposition-scoped likelihood, not a weight.

For evidence group `g` with model context `M_g` and scope `scope(g)`:

```
φ_g(x) = p_θ(E_g | x_scope(g), M_g)
```

## Binary proposition

```
ℓ_g = log p(E_g | H=1, M_g) - log p(E_g | H=0, M_g)
```

## Multi-state proposition

Retain the full vector `[p(E_g|s_1), …, p(E_g|s_K)]`; never collapse to a scalar
unless the downstream update explicitly marginalizes.

## Required fields

`factor_id, group_id, proposition, scope, state_vocabulary, log_likelihoods,
calibration_version, quality, reliability, informativeness, source_observation,
acquisition_id, dependence_class, neutral, certificate, producer_version`.

## Semantics

- `log_likelihoods` are conditional on the proposition state and the model, not on
  the current posterior.
- A factor is applied once per belief version; the applied set is audited.
- `reliability` is a separate variable; it is not the softmax confidence.
- `neutral=true` requires a valid certificate (verified-untrusted) and makes the
  factor contribute exactly zero. Without a certificate, the factor is applied
  with its stated likelihood.
- Factors in one dependence group are combined through a joint likelihood before
  multiplication; they are never multiplied as if independent.

## Training

Factor heads are trained by maximum conditional likelihood on held-out
observations with target provenance. Prior correction uses the training base rate
and must be stored in the calibration artifact.

## Prohibited

Generic universal support weights; attention as likelihood; multiplying a
duplicate factor; treating a similarity score as a factor.
