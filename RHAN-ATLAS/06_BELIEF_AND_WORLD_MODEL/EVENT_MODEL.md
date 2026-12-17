# Event Model

**Status:** NORMATIVE · **Version:** 1.0

## Event hypothesis

```
EventHypothesis {
  event_id, type, participants[], start_ns, end_ns,
  support_refs[], posterior, uncertainty,
  temporal_dependencies[], version
}
```

## Types (initial)

`entity_appears`, `entity_disappears`, `entity_moves`, `entity_interacts`,
`occlusion_change`, `scene_change`. The vocabulary is versioned; new types require
defined observation factors.

## Inference

- Events are derived from the belief trajectory and factor supports, not from a
  separate detector that writes the posterior.
- An event is a hypothesis with a posterior and uncertainty; it is not a fact.
- Competing events (e.g. disappearance vs occlusion) are retained as alternatives.

## Temporal dependencies

Events may share participants and overlap. A dependency records `causes`,
`enables`, `precedes`, `excludes`; only `precedes` is temporal and does not imply
causation. Causal claims require the SCM registry (Section 08).

## Audit

Every event retains the factor/observation ids that support it. Removing support
via a correction invalidates the event and triggers recomputation.
