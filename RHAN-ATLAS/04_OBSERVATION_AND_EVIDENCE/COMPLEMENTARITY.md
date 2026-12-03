# Complementarity

**Status:** NORMATIVE (contract) / UNSUPPORTED (validated capability) · **Version:** 1.0

Complementarity means two observations provide more joint information about a
proposition than the sum of their marginal informations, typically because they
share a nuisance variable and differ on the signal.

## Formal condition

For proposition `H` and observations `E1,E2`:

```
I(H; E1,E2) > I(H;E1) + I(H;E2)   (synergy)
```

Conditional mutual information `I(H;E1|E2) > 0` is the minimal signature; it is
not sufficient to prove a shared-latent mechanism.

## Why it is not implemented

Visual validity V1 found complementarity unmeasurable on CO3D: the data lacks the
controlled shared nuisance and the per-source labels needed to separate synergy
from correlated noise. V3.1's K=2 shared-latent mixture was worse than K=1 on every
split and was rejected.

## Contract

The system may represent a `shared_latent` in a `DependenceRecord` and compute a
joint factor. It must not add an independent complementarity loss, and it must not
claim complementarity recognition without:
1. a benchmark with known shared nuisance,
2. a joint-latent model that beats a marginal model,
3. an ablation isolating the joint term.

Until then the capability is `UNSUPPORTED`.
