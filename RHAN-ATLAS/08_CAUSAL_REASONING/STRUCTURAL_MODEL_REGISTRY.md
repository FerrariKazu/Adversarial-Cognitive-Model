# Structural Model Registry

**Status:** NORMATIVE (contract) / DEFERRED (execution) · **Version:** 1.0

## Registry entry

```
StructuralCausalModel {
  scm_id, version,
  variables: [{name, unit, type, time_index}],
  graph: {nodes[], directed_edges[]},
  parent_sets: {child: [parents]},
  structural_equations: {var: expression},
  noise_distributions: {var: distribution},
  interventions: [{name, target, mechanism}],
  identification_assumptions: [],
  confounding_assumptions: [],
  evidence_provenance: [],
  supported_scope: {tasks[], domain, time},
  validated: bool
}
```

## Requirements

- Every variable has a unit and time semantics.
- Every edge has a stated justification or is marked hypothetical.
- The graph is acyclic unless a dynamic cycle is explicitly time-unrolled.
- Interventions specify whether they act on the physical world or only on the
  camera/observation process.
- Camera movement is an intervention on the observation process, not on the
  physical scene.

## Scope

Only registered SCMs may answer `do` or counterfactual queries. An unregistered
query returns `NOT_IDENTIFIED`, never a guessed effect.
