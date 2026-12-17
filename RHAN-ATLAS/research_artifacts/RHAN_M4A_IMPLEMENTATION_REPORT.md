# RHAN_M4A_IMPLEMENTATION_REPORT

## Code

- `MulMON_REPRODUCTION/m4a_assessment.py` (canonical) and `MulMON_REPRODUCTION/scripts/m4a_assessment.py` (copy).
- `MulMON_REPRODUCTION/scripts/run_m4a_invariance.py` (invariance verification).
- Tests: `tests/test_m4a_assessment.py` (14 tests, all pass), `tests/test_rhan_m4a_assets.py`.

## Measured vs estimated

- Measured (deterministic from inputs): reconstruction residual, NELBO, segmentation entropy, blur, brightness, contrast, input validity, mask quality, missing metadata, camera rotation/translation diff, image/patch diffs, visible-region changes, similarity, exact duplicate status, latent displacement, counts, processing time.
- Estimated/unvalidated: online contribution (UNDETERMINED; proxies explicitly unvalidated). Offline contribution is a measured experimental quantity (held-out query RMSE improvement) but only available offline.

## Offline contribution isolation

Online assessment sets `online_status=UNDETERMINED` and `query_gt_accessed=False`. Offline marginal contribution only populated when explicitly passed as `offline_marginal_contribution`. No query ground truth accessed in online path.

## Invariance

`RHAN_M4A_INVARIANCE_RESULTS.json`: max_state_diff 0.0, max_query_recon_diff 0.0, max_query_seg_diff 0.0, max_refinement_count_diff 0, n_scenes 5.

## Deterministic replay

`replay_assessments` reconstructs assessments from ledger records; tested deterministic.

## Future interfaces

7 stub classes raising NotImplementedError. Documented, not implemented.