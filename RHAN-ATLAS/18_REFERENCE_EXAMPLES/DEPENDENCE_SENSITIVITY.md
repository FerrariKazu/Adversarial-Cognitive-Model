# Dependence Sensitivity Reference Example

**Status:** ILLUSTRATION · **Version:** 1.0

## Setup

Two factors `E1,E2` for the same proposition, with individual log-likelihood
ratios `ℓ1=1.0`, `ℓ2=1.0`. Their dependence is unknown.

## Independent reference

`ℓ_ind = ℓ1 + ℓ2 = 2.0` → odds `e^2=7.39`.

## Sensitivity band

Model the pair with a Gaussian copula / shared-latent strength `ρ ∈ [0,1]` and a
joint likelihood that interpolates between independent (`ρ=0`) and fully redundant
(`ρ=1`, the pair contributes the stronger single factor):

```
ℓ(ρ) = (1-ρ)(ℓ1+ℓ2) + ρ max(ℓ1,ℓ2)
```

| ρ | ℓ(ρ) | odds |
|---:|---:|---:|
| 0.00 | 2.00 | 7.39 |
| 0.25 | 1.75 | 5.75 |
| 0.50 | 1.50 | 4.48 |
| 0.75 | 1.25 | 3.49 |
| 1.00 | 1.00 | 2.72 |

The report is the interval `[2.72, 7.39]`, not a single 7.39. A decision that is
stable across the band may proceed; a decision that flips is flagged
`DEPENDENCE_SENSITIVE`.

## Why this is not a dependence detector

`ρ` is an assumption/sensitivity parameter, not an estimated physical mechanism.
A verified certificate can replace the band with a joint likelihood. Similarity
scores may not set `ρ`.

## Test

V-04: generate data with a known shared latent; the band must cover the true
posterior for the tested range; a monotone shift with `ρ` is required.
