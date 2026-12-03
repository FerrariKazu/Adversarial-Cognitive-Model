# Canonical World State

**Status:** NORMATIVE · **Version:** 1.0

The belief engine owns the only authoritative state. `BeliefSnapshot` is the
machine representation:

```
BeliefSnapshot {
  belief_version: uint64
  epoch: int64
  timestamp: {start_ns, end_ns}
  filter: ParticleSet
  smoothed: LagHistory | null
  boundary: LagBoundaryCheckpoint
  entities: EntitySummary[]        # projection, not a second truth
  scene_relations: SceneRelation[]
  events: EventHypothesis[]
  conflicts: ConflictRecord[]
  uncertainty: UncertaintyRecord
  inference_status: {state, reason, assignment_tail_bound, ess, budget}
  provenance: {observation_ids, factor_ids, checkpoint_id}
}
```

## Entities

An entity is a persistent identity hypothesis, not a detection.

| Field | Meaning |
|---|---|
| `entity_id` | stable 128-bit id, birth epoch recorded |
| `existence_probability` | marginal over particles of ξ=1 |
| `identity_alternatives` | discrete hypotheses with weights |
| `category_distribution` | categorical over task categories + unknown/other |
| `attributes` | typed distributions (color family, visibility, …) |
| `spatial_state` | per-particle UKF mean + sqrt covariance |
| `motion_state` | part of the same 8-D state (velocities) |
| `visibility` | visible / partial / occluded / outside FOV |
| `temporal_history` | references into the lag, not duplicated state |
| `provenance_refs` | observation/factor ids |
| `uncertainty` | state + model + calibration references |

## Two relation types (must not be merged)

- `Q_ij,t`: **scene relation** (left-of, contains, occludes, interacts).
- `R_g`: **evidence dependence** (same acquisition, same source group, shared
  latent, unknown). `R_g` never asserts a physical relationship.

## Events

`EventHypothesis {event_id, type, participants[], start, end, support_refs[],
posterior, uncertainty, dependencies[]}`. Events are derived from state and
factors; they are not a second observation store.

## Projections

Association, world model, memory and decision components receive read-only
`BeliefSnapshot` projections. They may cache derived indexes keyed by
`belief_version`; a cache with a stale version is invalid.
