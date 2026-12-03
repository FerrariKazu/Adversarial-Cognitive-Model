# G5 RHAN R2 Implementation Fix

## Defect

`rhan_atlas/training/detector.py` `QueryDetectorHead.reset_parameters` initialized all
one-dimensional parameters to zero, including LayerNorm weights, disabling
normalization and killing the transformer body.

## Fix Applied

- LayerNorm weights initialized to exactly 1.0.
- LayerNorm biases initialized to exactly 0.0.
- Matrix-valued weights retain Xavier uniform initialization.
- Other biases retain zero initialization.
- Deterministic seed handling preserved via `torch.Generator().manual_seed(seed)`.
- Module-aware initialization (`isinstance(module, nn.LayerNorm)`) prevents future
  normalization layers from inheriting generic bias zeroing.

## Calibration Guard

`fit_validation_temperature` now accepts only the `calibration` partition tag,
distinguishing training/calibration/pilot. Labels constructed via one-to-one
detection matching (frozen evaluator) instead of all-positive frame labels.

## Files Changed

- `rhan_atlas/training/detector.py`
- `tests/test_rhan_atlas_r2_detector.py` (new)
- `scripts/g5_train_rhan_head_r2.py` (new)
- `scripts/g5_r2_diagnostics.py` (new)
- `scripts/g5_calibrate_rhan_r2.py` (new)

## Checkpoint

New checkpoint: `checkpoints/rhan_head_r2.pt`
Content hash: `11df1f6283f3af98405e09c6de4286112a8717a9166bdcd7e7e3c910314111a7`
Original defective checkpoint preserved: `b2b55b88573a7656f440bd3a99bf67d0f5e62b18f572a06f93a088eacbd0dfd9`
