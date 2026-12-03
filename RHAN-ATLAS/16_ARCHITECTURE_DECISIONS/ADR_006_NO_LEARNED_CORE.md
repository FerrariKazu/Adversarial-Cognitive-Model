# ADR-006 — No Learned Recurrent Evidence Core

**Status:** Accepted

## Context

V2 found the recurrent state null or harmful; V3's belief supervision did not
establish a general advantage; V3.1's learned mixture failed.

## Decision

The filter's discrete/continuous inference is fixed mathematics. Learning is
confined to representations, measurement models, factor likelihoods, reliability,
world dynamics, policies, and calibration.

## Consequences

- Belief supervision can train upstream models but cannot replace likelihood
  semantics.
- No end-to-end gradient through the discrete enumeration.
- A future learned component requires an ADR and a measured advantage over the
  structured baseline.

## Rejected alternatives

End-to-end differentiable particle filter as the core; recurrent evidence
accumulator; learned assignment policy replacing enumeration.
