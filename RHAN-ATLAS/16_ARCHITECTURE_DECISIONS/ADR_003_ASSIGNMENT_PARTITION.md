# ADR-003 — Disjoint Murty / Branch-and-Bound Partition

**Status:** Accepted

## Context

Additive assignment factors admit k-best enumeration via Murty; non-additive joint
factors do not. Combining residual bounds over overlapping spaces would
double-count omitted mass.

## Decision

Each global assignment class is enumerated by exactly one algorithm. Additive
classes use Murty + Hungarian; non-additive classes use best-first B&B with an
admissible lower bound. The union is disjoint; the global residual bound is
computed over the union.

## Consequences

- A factor without an admissible lower bound forces `INCOMPLETE`.
- The dispatcher must classify factors correctly; a misclassification is a bug.
- The residual bound remains an assignment-truncation bound only.

## Rejected alternatives

Enumerate everything with B&B (slower, no need); Murty on an approximate additive
surrogate (invalidates the bound).
