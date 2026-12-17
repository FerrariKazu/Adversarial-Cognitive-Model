# RHAN_M4B_PROTOCOL

## Purpose

Determine whether RHAN's existing M4-A evidence-assessment measurements predict the task-conditioned value of incoming observations. M4-B is exploratory counterfactual analysis only: no training, no controller, no architecture changes, no automatic admission/rejection.

## Hard boundaries

- No neural training, fine-tuning, checkpoint modification.
- No learned evidence-admission controller.
- No automatic observation rejection or duplicate suppression.
- No MulMON recurrence or inference changes.
- No canonical RHAN architecture, ADR, or 16-ambition changes.
- No modification of historical R4/M1/M2/M3/M4-A artifacts.
- No G5 holdout or R4f-C1 replication access.
- No Git commits.
- CLEVR-Aug results remain exploratory/synthetic and exposed.

## M4-A verification

Before experimentation, M4-A integration was verified:

- Canonical implementation: `MulMON_REPRODUCTION/m4a_assessment.py`.
- Alias shims (`evidence_assessment`, `assessment_layer`, `m4a`, `m4a_evidence`, `rh_m4a_assessment`, and `scripts/*`) delegate to the canonical module.
- No duplicate source of truth: alias files contain only re-exports.
- Assessment determinism verified by `tests/test_m4a_assessment.py`.
- `query_gt_accessed=False` for online assessment; online contribution remains `UNDETERMINED`.
- Offline contribution is only populated when explicitly passed as `offline_marginal_contribution`.
- M4-A remains passive and prediction-invariant.

## Operational definitions

- Task-conditioned redundancy: negligible additional held-out task benefit relative to a matched computation control. Visual similarity alone is insufficient.
- Task-conditioned complementarity: improvement on held-out viewpoints or object regions poorly supported by the existing evidence state. Camera separation alone is insufficient.
- Computational refinement: recurrent-state improvement without new visual information; distinguished from information acquisition.
- Interaction: joint contribution differs from sum of individual contributions; positive and negative interactions are measured.

## Experiment design

Fixed recurrent starting state from prior views `[0,1]`. Candidate views:

- Familiar: exact duplicate of prior view 0.
- Near-duplicate: non-prior view with minimum camera separation to prior views.
- Novel: non-prior view with maximum minimum camera separation to prior views.

For each scene, evaluate:

1. State after processing `S` (baseline).
2. State after `S + x` for each candidate.
3. State after `S + x + y` for each candidate pair, in both orders.
4. State after `S + x + y + z` (all three candidates).
5. Repeated-observation control `S + prior[0]`.

All comparisons use identical query views `[5..9]`, identical scenes, controlled RNG, same checkpoint/preprocessing. Held-out query reconstruction and segmentation are measured before/after each intervention. Paired scene-level comparisons are used.

No mathematically faithful no-image refinement control exists in MulMON; repeated observation is an upper bound on refinement benefit and is documented as a limitation. No zero-image or fabricated observations are used.

## Measurements

- Global reconstruction improvement (query RMSE).
- Global segmentation improvement (query mIoU).
- Per-query-view improvement.
- Per-region improvement: 8x8 spatial patches and object/background regions from ground-truth masks.
- Improvement on poorly reconstructed regions (top quartile base patch error).
- Change in error on well-supported regions (bottom quartile base patch error).
- Reconstruction and segmentation are reported separately.

## Pairwise and set-level interactions

For candidates `x`, `y`:

- Marginal improvements for `x` and `y`.
- Joint improvement for `x+y`.
- Interaction = joint improvement - (marginal x + marginal y).
- Order sensitivity: `S+x+y` versus `S+y+x`.
- Triple interaction for all three candidates.

Negative interactions indicate subadditive/redundant overlap; positive interactions indicate synergy.

## Candidate descriptors

M4-A descriptors are evaluated independently and in explicitly justified combinations:

- Quality: residual, NELBO, segmentation entropy, blur, brightness, contrast, input validity.
- Novelty: camera separation, camera rotation/translation diff, image MSE, patch diff, mask IoU/diff, visible-region changes.
- Computation: latent-state displacement, update count, refinement iterations, processing time.

Exploratory Pearson correlations are reported. No threshold is selected to maximize exposed-data performance. Offline counterfactual benefit is never treated as an online feature.

## Statistical analysis

- Paired scene-level comparisons.
- Means, distributions, per-scene contributions.
- 95% paired bootstrap confidence intervals with 10,000 resamples.
- Per-viewpoint and per-region results.
- Pairwise interaction distributions.
- Fixed RNG configuration.
- No pixel-level pseudo-replication: bootstrap resamples scenes, not pixels.

## RNG configuration

- Model setup seed: 0.
- Query sampling seed: 999 (reset per query).
- Bootstrap seed: 20260403.
- Candidate corruption: none in primary M4-B counterfactuals.
- Dataset order: released test scenes in stored order; positions 0-19 used for M4-B.

## Deliverables

- `RHAN_M4B_PROTOCOL.md`
- `RHAN_M4B_COUNTERFACTUAL_RESULTS.json`
- `RHAN_M4B_REDUNDANCY_ANALYSIS.md`
- `RHAN_M4B_COMPLEMENTARITY_ANALYSIS.md`
- `RHAN_M4B_INTERACTION_ANALYSIS.md`
- `RHAN_M4B_DESCRIPTOR_VALIDATION.md`
- `RHAN_M4B_FACTORCL_TRANSFER_ANALYSIS.md`
- `RHAN_M4B_CAFE_TRANSFER_ANALYSIS.md`
- `RHAN_M4B_FINAL_DECISION.md`
- Executable script: `MulMON_REPRODUCTION/scripts/run_m4b_counterfactual.py`
- Tests: `tests/test_rhan_m4b_assets.py`, `tests/test_m4b_counterfactual.py`
- M4-A integration verification recorded above.

## Evidence and claim controls

- All observations retained; no admission/rejection.
- Measured visual novelty, offline task-conditioned contribution, computational refinement benefit, semantic complementarity, statistical association, and causal influence are reported separately.
- Correlation between novelty and contribution is not treated as causation.
- CLEVR-Aug results are exploratory and synthetic.

## Hashes (SHA256)

- `MulMON_REPRODUCTION/scripts/run_m4b_counterfactual.py`: `196bad0b43c7fdf53c1d58b187aab0c01da8cd0ec718907a6c2030d2802aa1da`
- `RHAN_M4B_COUNTERFACTUAL_RESULTS.json`: `c4a654aafc802f2685e3be4b03ffe0db98a1580497f719e6eb7cfcfb90aaf6f5`
- `MulMON_REPRODUCTION/m4a_assessment.py` (canonical, unchanged): `193e6beb9d19e720e29e606089f7f9b1ad79aa799664bb4ec1ea475db46404d2`
