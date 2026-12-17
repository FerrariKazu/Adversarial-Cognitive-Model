# MULMON_M3C_PROTOCOL

## Purpose

Diagnostic transfer experiment: test whether M3-A/M3-B quality, novelty, complementarity, and recurrent-computation findings transfer to the official MulMON CLEVR-Aug dataset. No training, no controller, no architecture changes.

## Boundaries

- No neural training or fine-tuning.
- No checkpoint modification.
- No learned admission controller.
- No canonical RHAN architecture/ADR changes.
- No modification of M1/M2/M3-A/M3-B historical artifacts.
- No G5 holdout or R4f-C1 replication access.
- All work under `MulMON_REPRODUCTION/`.
- No Git commits.

## Dataset and checkpoint

- Dataset: official MulMON CLEVR-Aug release (`clevr_aug.tar.gz`, Google Drive id 1dL_YeGSINghTTHoOd8gjbSMm2u5CagJa), extracted to `MulMON_REPRODUCTION/mulmon_datasets/clevr/clevr_aug/`.
- Released archive SHA256: d21f896e49810100da9589b2ccf86817971d8ba23351d8fcc27075b774a8a92a.
- Released test scenes: 628 (image_index 3310-3999); released train scenes: 3000 (image_index 0-2999). Authors document 2434 train / 500 test; released differs (see audit).
- Checkpoint: `MulMON_REPRODUCTION/logs/aug_MulMON_log/saved_models/checkpoint-epoch2000.pth`, SHA256 78329cd358b8774bc99101ce5bdbfa7d35c37ab43456d63d02b0bc79c7611c77, epoch 3000, MulMON, 64x64, 7 slots, latent_dim 16.

## Split

- 628 test scenes sorted by image_index.
- 50 scenes: exploratory development (positions 0-49).
- 450 scenes: sealed final evaluation (positions 50-499).
- 128 scenes unused.
- Manifests frozen and hashed in `MULMON_M3C_SPLIT_MANIFESTS.json`.

## Factorial conditions (M3-B parity)

A. Familiar-clean (exact duplicate prior view, no corruption).
B. Novel-clean (maximally separated view, no corruption).
C. Familiar-corrupted (4 corruption types).
D. Novel-corrupted (4 corruption types).

Corruptions: Gaussian noise, blur, brightness/contrast, partial occlusion. Paired scenes, matched viewpoints, equivalent recurrent starting states. Query views fixed [5..9]. Prior views [0,1].

## Controls

- Baseline prior-only (views [0,1]).
- Repeated observation (process prior view 0 again).
- Near-duplicate view (closest non-prior view).
- Counterfactual complementarity (counterfactual state change).

## Measurements

Per sample: query RMSE, query mIoU, reconstruction residual, NELBO, posterior variance, segmentation entropy, slot contribution variance, state change, input quality metrics, camera separation, image/patch/mask differences.

## RNG

- Model setup seed 0.
- Query sampling seed 999 (reset per query).
- Corruption seeds deterministic per scene/view/corruption.
- Slot analysis: 30 dev scenes, each of 5 views used once as first view (full permutation).

## Runtime

- 64x64 native resolution (checkpoint). 128x128 not supported by checkpoint architecture (fixed MLP dims).
- RTX 4060.

## Deliverables

See task list; all under project root. No overwrite of M1/M2/M3-A/M3-B artifacts.