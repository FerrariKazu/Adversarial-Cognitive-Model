# ADR-011 — Particle Population and Assignment Budgets

**Status:** Accepted

## Context

The FL-RBPF must keep parent, candidate, retained, and checkpoint populations
consistent while bounding assignment search.

## Decision

Parent, candidate, retained, and checkpoint populations are each 512. Maximum
persistent particles are 1536 and maximum working memory is 256 MiB. Assignment
enumeration is capped at 64 assignments; search-node expansion is capped at 4096
nodes. These are separate budgets. Tail tolerance `1e-4` is posterior mass, not
log weight.

## Consequences

- One assignment is sampled uniformly from enumerated assignments.
- The correction term is `log K_actual`.
- No top-K child expansion is used.

## Rejected alternatives

Top-K child expansion; conflating assignment and search-node budgets; using log
weight as tail tolerance.
