# Visual Ontology v1

**Status:** NORMATIVE · **Version:** 1.0.0 · **Ontology id:** `visual-ontology-v1`

Only these propositions may be compiled into factors in the initial profile. An
extension requires a new ontology version and defined supervision.

| Proposition | State vocabulary | Scope | Measurement source |
|---|---|---|---|
| `entity_present(e,t)` | {0,1} | entity, epoch | detection + visibility + existence model |
| `category(e,t)` | `C` task categories + `unknown` + `other` | entity, epoch | category head |
| `color_family(e,t)` | `K_c` families + `unknown` | entity, epoch | color head |
| `visibility(e,t)` | {visible, partial, occluded, outside_fov} | entity, epoch | visibility head + mask |
| `image_geometry(e,t)` | continuous box/mask parameters | entity, epoch | box/mask heads + variance |
| `image_motion(e,t)` | continuous velocity/scale | entity, epoch | frame-to-frame state |
| `same_entity(i,j)` | {0,1} | detection pair | association features |
| `spatial_relation(e_i,e_j,t)` | typed relation set | entity pair, epoch | geometry + relation head |

## Prohibited inferences

- A non-detection is **not** `entity_present=0` unless the visibility and
  detection-probability model supports absence.
- Partially occluded pixels are **not** negative evidence.
- `same_entity` is a hypothesis, not a permanent merge.
- `spatial_relation` is a scene relation `Q`, not evidence dependence `R`.

## Versioning

Ontology changes bump `ontology_version`; factors compiled under an older version
remain readable but cannot be silently reinterpreted.
