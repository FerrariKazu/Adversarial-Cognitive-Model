# G1 freeze record (2026-12-30): NOT FROZEN

The owner approved the proposal in `G1_THRESHOLD_SPEC.md` on 2026-12-23. This record fixes what was
approved and lists what section 6 of the spec still requires. `default_gate_specs()["G1"]` keeps
`threshold = None`, so G1 remains BLOCKED.

## Approved
| Item | Value |
|---|---|
| Criterion | `stage0a_feature_parity_abs_diff <= 1e-4` |
| Vectors | L2-normalised float32, per component, maximum absolute difference |
| Derivation id to use | `preregistered:g1_spec_v1` (a priori, float32 arithmetic) |
| Encoder | timm `vit_base_patch14_dinov2.lvd142m` @ `4685c99dabffe5affac90bd99dbffd25801ae58d` |
| Weights SHA-256 (local file) | `55cbb5d887b336d430e649c277b85a1429e724871f9d02ac16203235886d8c7b` |

The weights hash has not been compared with the Stage 0A manifest (`backbone_weights_sha256`).

## Missing before it can be frozen
1. The Stage 0A reference extraction on the calibration set (B-001).
2. The calibration set: at least 64 images, 8 sequences, 4 categories, seed and hashes recorded.
3. Measured same-device re-extraction difference; if above 1e-4, investigate and do not freeze.
4. The smallest effect that matters, from the owner, for the power analysis that gives `min_clusters`.
5. GPU parity (spec section 5) stays open and is reported separately.
