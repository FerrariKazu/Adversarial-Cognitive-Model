# ADR-009 — Unknown Dependence Uses Sensitivity Bands

**Status:** Accepted

## Context

Visual validity V1 found similarity is not dependence and the sequence dependence
signal is weak. Assuming independence would overstate evidence.

## Decision

When dependence is unknown, evaluate an equicorrelated Gaussian copula sensitivity
set with `rho in {0, 0.25, 0.5, 0.75, 1}`. The `rho=0` member is an
`INDEPENDENCE_CANDIDATE` only; no single member is an authoritative posterior.
Decisions sensitive across the set must abstain or report the range. Similarity
never sets the dependence class by itself.

## Consequences

- Decisions may be unstable across the band; that instability is reported.
- A verified certificate is required to use a joint likelihood.
- Similarity never sets the dependence class by itself.

## Rejected alternatives

Assume independence (overconfident); assume full dependence (discards evidence);
learn a dependence detector from similarity (unsupported).
