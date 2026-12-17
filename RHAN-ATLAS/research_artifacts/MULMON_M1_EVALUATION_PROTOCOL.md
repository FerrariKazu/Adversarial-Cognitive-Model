# MULMON_M1_EVALUATION_PROTOCOL

## Objective

Determine whether MulMON's recurrent object-slot state genuinely benefits from progressively accumulating distinct visual observations, using the official pretrained checkpoint and supplied `clevr_mv` test population.

## Boundaries

- No neural training or checkpoint modification.
- No canonical RHAN architecture or ADR changes.
- No G5 holdout or R4f-C1 access.
- No reuse of exposed CO3D populations.
- Work isolated under `MulMON_REPRODUCTION/`; root deliverables are evaluation artifacts only.
- Compatibility modifications limited to the existing Python 3.10/torch 2.11 adaptations.

## Verified reproduction

- Source repository: https://github.com/NanboLi/MulMON
- Source revision: `2175dcf5ec908d7ff4822b24eea3af1d70e7776a`
- Checkpoint: `MulMON_REPRODUCTION/logs/mv_MulMON_log/saved_models/checkpoint-epoch2000.pth`
- Checkpoint SHA256: `e472efb46b1c2377a6c5e60d899421a1a00ce9df5725128dfffbedf444d56ebd`
- Dataset: `clevr_mv`, 10 views per scene. Test split contains 200 scenes (train split contains 1500).
- Environment: Python 3.10.12, torch 2.11.0+cu130, CUDA available, NVIDIA GeForce RTX 4060.
- Compatibility patches: attrdict collections imports to `collections.abc`; `visualisation.save_single_image` converts float arrays to uint8 before `imageio.imwrite`.
- The earlier 20-scene pretrained measurements were reproduced by the same evaluation path.

## Viewpoint and scene selection

- Deterministic natural scene order, scenes 0..199.
- Observation pool view indices: `[0, 1, 2, 3, 4]`.
- Held-out query view indices: `[5, 6, 7, 8, 9]`, identical for every condition and budget.
- Observation budgets: 1, 2, 3, 5 views.
- Query views are never used to update slot state.

## Controlled conditions

A. Sequential MulMON: initialize once and update slot state as observations arrive.  
B. Last-view-only: fresh state, process only the last observation of the budget.  
C. Repeated-view: repeat the first observation instead of adding distinct evidence.  
D. Observation-order: same observations in reversed and seeded random order.

## Metrics

Primary endpoint: previously unseen query views.

- Query-view reconstruction RMSE.
- Query-view segmentation mIoU.

Secondary: observed-view reconstruction RMSE and segmentation mIoU.

Segmentation uses MulMON's Hungarian-style IoU matching (`utils.match_or_compute_segmentation_iou`, threshold 1.0), with predicted hard masks assigned by argmax and matched to ground-truth masks.

## State analysis

After every observation, record slot latent `lmbda`, L2 latent change, per-slot change, reconstruction improvement, segmentation improvement, and sensitivity to order/repetition.

## Statistics

Paired comparisons at scene level, 200 scenes. Report mean, standard deviation, median, distribution, and 95% paired bootstrap confidence intervals with 10,000 resamples. Pixels and frames are not independent samples.

## Resources

Record GPU memory, system RAM, runtime per observation/scene/query, model parameter count, and peak memory. The benchmark is used to judge whether the RTX 4060 can support subsequent controlled ablations.

## RHAN readiness

Assess serialization/restoration determinism, external referencing of observations and updates, passive evidence-ledger output invariance, replay support, duplicate identification, and provenance attachment without modifying MulMON. No RHAN evidence ledger is implemented in M1.
