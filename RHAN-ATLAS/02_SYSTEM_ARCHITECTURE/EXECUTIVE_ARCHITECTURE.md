# Executive Architecture

**Status:** NORMATIVE · **Version:** 1.0

RHAN is one loop with one authoritative state. Encoders measure; the evidence
compiler turns measurements into proposition-scoped factors; the FL-RBPF fuses
factors into a particle posterior; the world model predicts; the decision system
acts or abstains; the adaptive controller decides whether to spend sensing or
computation budget; audit records every transition.

```
                 ┌────────────────────────────────────────────────────┐
 RGB / depth /   │ SS1 Encoders → SS2 Observation manager → SS3 Entity │
 audio / text ──►│ association → SS4 Factor compiler → SS5 Dependence │
                 │ engine → SS6 Reliability → SS7 FL-RBPF belief      │
                 │ engine → SS8 World model → SS9/10 Adaptive → SS11  │
                 │ Decision → SS12 Memory → SS13 Audit                │
                 └────────────────────────────────────────────────────┘
```

## The three separations that define correctness

1. **Measurement vs belief.** A detector output, a similarity score, or an
   encoder confidence is not a posterior. Only SS7 writes the posterior.
2. **Evidence vs dependence.** A factor is a likelihood for a proposition. A
   dependence relation says which factors may be multiplied. The two are stored
   separately (`EvidenceFactor` vs `DependenceRecord`).
3. **Sensing vs computation.** A sensing action creates a new acquisition; a
   computation action re-processes an existing one. Only the former may add an
   independent observation record.

## Initial profile (frozen)

| Parameter | Value |
|---|---|
| Camera | one fixed RGB camera |
| Geometry | image plane, 8-D per entity |
| Particles | 512 |
| Lag | 30 epochs, capped at 2 s |
| Association | single camera, global assignment with births/clutter |
| Evidence | typed factors, proposition scope |
| Budget | 3 computation refinements/epoch, 2 active requests/episode |
| Backbone | ViT-B/14-class multi-scale encoder |
| Entity representation | 256-D object token + typed heads |

## What is deliberately absent

Metric 3D, moving camera pose, multi-camera association, arbitrary cross-entity
continuous covariance, learned reliability, causal identification, operational
safety certification. Each absence is explicit in outputs when it matters.
