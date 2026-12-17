# MULMON_M3B_DATA_AND_CHECKPOINT_AUDIT

## Checkpoint

- Path: `MulMON_REPRODUCTION/logs/mv_MulMON_log/saved_models/checkpoint-epoch2000.pth`
- SHA256: `e472efb46b1c2377a6c5e60d899421a1a00ce9df5725128dfffbedf444d56ebd`
- Architecture: MulMON, epoch 2000.
- No weights changed in M3-B.

## Dataset

- Benchmark: CLEVR-MV.
- Test file: `mulmon_datasets/clevr/clevr_mv/clevr_mv_test.json`
- Scenes: 200.
- Views per scene: 10 (indices 0-9).
- Observed views in experiments: 0-4. Held-out query views: 5-9.
- Objects: 2-4 (shape gallery 4 classes including background handling).
- Image size: 64x64.

## Training provenance

- Training file: `clevr_mv_train.json`, 1500 scenes, 10 views each.
- No path overlap between train and test scene data paths (0 overlap).
- Therefore the checkpoint was not trained on the exact test scene files used here.
- However, all 200 test scenes have been used repeatedly in M1, M2, and M3-A; they are not fresh independent validation.

## Prior exposure record

- M1: multi-view accumulation on CLEVR-MV test scenes.
- M2: prediction-invariant evidence retention and repeated-processing experiments.
- M3-A: signal audit, causal attribution, conflict diagnostics on subsets of the same 200 test scenes.
- M3-B uses scenes 0-49 for factorial analysis and scenes 0-29 for slot analysis, subsets of the same previously exposed test set.

## Conclusion

Checkpoint provenance is internally consistent and test/train scene files do not overlap. Nevertheless, M3-B remains exploratory development evidence on previously exposed scenes; no independent validation or generalization claim is made.
