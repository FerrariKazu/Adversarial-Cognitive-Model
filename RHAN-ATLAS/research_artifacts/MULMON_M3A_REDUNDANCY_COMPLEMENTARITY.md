# MULMON_M3A_REDUNDANCY_COMPLEMENTARITY

## Operational definitions

- Redundant observation: an observation that contributes little additional useful information under a matched-computation comparison. Operationally, if processing it changes the recurrent state but does not improve (or worsens) held-out query RMSE/mIoU relative to a control with the same number of refinement updates, it is redundant for information acquisition.
- Complementary observation: an observation that improves prediction on held-out query viewpoints/regions that were poorly supported by the existing observation set.

## Counterfactual method

1. Establish state from a fixed observation sequence.
2. Add candidate observation.
3. Compare against a matched-computation control without that candidate (skip update, preserving refinement count where possible).
4. Evaluate both on identical held-out query views.
5. Repeat with candidate omitted and with other subsets.

## Evidence from M2 (200 scenes)

- distinct5 passive: query RMSE 0.0461, mIoU 0.7334.
- repeated5 passive: query RMSE 0.0523, mIoU 0.7147.
- repeated5 - distinct5: RMSE +0.00622 (CI +0.00463,+0.00807), mIoU -0.01870.
- Suppressing exact duplicates in repeated5: RMSE +0.01483 vs passive (CI +0.01229,+0.01794), showing repeated processing itself improves inference even without new visual information.
- Mixed interleaved duplicates: suppression harm RMSE +0.00204 (CI +0.00099,+0.00306).

## Causal attribution (100 scenes)

- First observation causes large state change (mean total 45.72) and large query gain (RMSE delta 0.0773).
- Marginal causal influence diminishes: step4 state change 4.48, RMSE delta 0.0010.
- All 7 slots change on every update; no slot frozen. Per-slot changes are balanced (no single slot dominates).

## Viewpoint diversity

- Camera metadata available (normalized view points). Viewpoint diversity can be estimated from cosine distance between view point vectors.
- Exact cross-view object correspondence is not available in the evaluation harness; slot identity is handled via Hungarian matching at evaluation time. This limits semantic-level complementarity claims.

## Connection to prior literature

- FactorCL (shared/view-specific information): applicable conceptually; MulMON's view-conditioned decoder separates view-specific rendering from slot content, but no shared/view-specific decomposition is explicitly learned or measured.
- CAFE (correlation-aware multi-view fusion): not implemented; MulMON refines a single latent state sequentially rather than fusing correlated views in one step.
- Object-centric LeJEPA (preservation of instance distinctions): not implemented; slots are not explicitly regularized for instance distinctness beyond reconstruction.

These methods are reviewed for applicability only; none implemented in M3-A.

## Conclusion

- Redundancy and complementarity can be operationally measured via matched-computation counterfactuals and held-out query metrics.
- Distinct views are complementary (lower RMSE than repeated views).
- Repeated observations are not informationally new but still improve inference via additional refinement computation.
