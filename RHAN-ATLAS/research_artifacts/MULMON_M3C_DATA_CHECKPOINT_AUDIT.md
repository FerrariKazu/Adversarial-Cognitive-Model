# MULMON_M3C_DATA_AND_CHECKPOINT_AUDIT

## Checkpoint

- Path: `MulMON_REPRODUCTION/logs/aug_MulMON_log/saved_models/checkpoint-epoch2000.pth`
- SHA256: `78329cd358b8774bc99101ce5bdbfa7d35c37ab43456d63d02b0bc79c7611c77`
- Architecture: MulMON, epoch 3000 (file named epoch2000), 64x64, 7 slots, latent_dim 16, v_in_dim 3, view_dim 3.
- No weights changed in M3-C.

## Dataset

- Benchmark: CLEVR-Aug (released).
- Test file: `mulmon_datasets/clevr/clevr_aug/clevr_aug_test.json`
- Train file: `mulmon_datasets/clevr/clevr_aug/clevr_aug_train.json`
- Test scenes: 628 (image_index 3310-3999); Train scenes: 3000 (image_index 0-2999).
- Views per scene: 10 (indices 0-9). Observed: 0-4, query: 5-9.
- Objects: 3-6 per scene. Shape gallery: background, diamond, duck, mug, horse, dolphin (6 classes).
- Image size: 64x64. Masks: (V,64,64,1+N) (N objects).

## Compatibility issue (released vs paper)

- Authors document 2,434 training scenes and 500 test scenes for CLEVR-Aug.
- Released dataset has 3,000 train and 628 test scenes.
- README states published clevr_aug differs slightly from paper's CLE-Aug (added shapes such as dolphins).
- Released test image indices (3310-3999) are disjoint from released train indices (0-2999): 0 overlap at file level. Training/test separation holds within the release.
- Checkpoint was trained by authors on their (paper) version; exact training population cannot be verified against released indices. However, released test indices do not overlap released train indices, so no direct train/test leakage within this release. Compatibility caveat: checkpoint may have been trained on a different scene subset/version, so results are transfer evidence, not exact replication.

## Prior exposure record

- M3-C uses dev scenes 0-49 (positions) and final 50-499; all are previously unseen test scenes from the released set (not used in M1/M2/M3-A/M3-B, which used CLEVR-MV).
- M3-B used CLEVR-MV 200 test scenes; M3-C uses CLEVR-Aug 628 test scenes (different distribution).

## Conclusion

Checkpoint and released dataset are sufficiently compatible to run inference (64x64, same camera convention, same loader). No retraining. Results are exploratory transfer evidence.