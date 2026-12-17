# MULMON_PRETRAINED_EVALUATION

## Setup

- Dataset: `clevr_mv`, 20 test scenes evaluated.
- Checkpoint: `checkpoint-epoch2000.pth` (mv_MulMON).
- GPU: NVIDIA GeForce RTX 4060.
- Observations per scene: 5.
- Query views evaluated separately.

## Metrics

- Observed reconstruction RMSE: 0.0461
- Query observation RMSE: 0.0440
- Observed segmentation mIoU: 0.7643
- Query segmentation mIoU: 0.7827

## Visual outputs

Generated files are under:

`MulMON_REPRODUCTION/logs/mv_MulMON_log/generated/`

These include observed/query RGB, reconstructions, component appearances, and segmentation maps.

## Conclusion

The pretrained checkpoint runs successfully and reproduces plausible multi-view reconstruction and segmentation behavior. Multiple observations contribute to the shared slot state used for query-view prediction.