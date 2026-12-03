# Claims Hierarchy

**Status:** NORMATIVE · **Version:** 1.0

Claims are separated so that a predictive result cannot silently become a causal
or mechanistic claim.

| Level | Claim | Evidence required | Current status |
|---|---|---|---|
| C0 | The system implements mechanism M | Code + deterministic test | Only for listed existing code; target code not built |
| C1 | M produces the specified structural invariant | Property test | V3.1 duplicate/gate invariants only |
| C2 | M improves a measured metric on development data | Preregistered or clearly exploratory comparison | V3.1 grouping; visual validity exploratory |
| C3 | M improves held-out confirmatory performance | Frozen split, paired test, correction | Stage 1C negative; Stage 1D not run |
| C4 | M identifies a dependence mechanism | Intervention/ablation that separates mechanisms | Not established |
| C5 | M supports calibrated uncertainty | NLL/ECE/coverage on untouched data | Not established |
| C6 | M supports causal claims | Identified SCM + intervention validation | Not established |

## Forbidden conflations

- attention weight ≠ evidence weight
- encoder confidence ≠ evidence reliability
- visual similarity ≠ statistical dependence
- predicted state ≠ observation
- predictive likelihood gain ≠ mechanism identification
- posterior probability ≠ calibrated probability
- provenance group ≠ statistically independent source
- assignment truncation bound ≠ finite-particle Monte Carlo accuracy
- exact duplicate identity ≠ perceptual near-duplicate
- one successful scenario ≠ representative performance

## Wording contract

User-facing text must use the term **provenance-aware grouping**, never
"statistical dependence detection". Duplicate handling is **exact content
identity**, never "near-duplicate detection". Similarity panels are
**diagnostics**, never suppression or reliability decisions.
