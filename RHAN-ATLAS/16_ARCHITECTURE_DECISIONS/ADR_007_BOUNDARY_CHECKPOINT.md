# ADR-007 — Boundary Checkpoint Is Forward Filtering

**Status:** Accepted

## Context

A fixed-lag filter must drop old epochs without losing the evidence they contain.
Using a future-conditioned smoothed marginal as the new boundary would leak future
information and double-count.

## Decision

`LagBoundaryCheckpoint` stores the normalized forward filtering posterior at the
oldest lag epoch. It is never multiplied into the posterior as evidence.

## Consequences

- Replay from the checkpoint is exact for the filtering posterior.
- Smoothing is recomputed within the lag, not persisted as the boundary.
- Checkpoint corruption refuses restore; parent fallback.

## Rejected alternatives

Store the smoothed marginal (future leakage); store raw factors only (unbounded
memory); store a point estimate (loses uncertainty).
