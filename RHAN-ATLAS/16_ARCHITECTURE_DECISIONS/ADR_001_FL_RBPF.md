# ADR-001 — FL-RBPF as the Committed Inference Core

**Status:** Accepted · **Date:** 2026-11-25

## Context

V2/V3 showed that a recurrent neural evidence accumulator did not beat mean-feature
aggregation and was sometimes harmful. The accepted architecture commits to a
structured probabilistic filter.

## Decision

Use a Fixed-Lag Rao-Blackwellized Multi-Hypothesis Particle Filter:
particles for discrete identity/existence, per-particle per-entity square-root
UKFs for continuous state, categorical posteriors for attributes, fixed-lag
smoothing, and a forward boundary checkpoint.

## Consequences

- The core is testable without a neural network.
- Discrete assignment truncation has an explicit bound.
- Cross-entity continuous covariance is not representable (documented).
- The filter is not an end-to-end differentiable recurrent model.

## Rejected alternatives

GRU/DeepSets/GNN evidence core; loopy BP; variational inference; a single
Gaussian filter with hard assignments.
