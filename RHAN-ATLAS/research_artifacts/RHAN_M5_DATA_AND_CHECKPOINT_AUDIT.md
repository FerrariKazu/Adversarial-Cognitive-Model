# RHAN_M5_DATA_AND_CHECKPOINT_AUDIT

## Official source
- Repository: https://github.com/NanboLi/MulMON (lead; not re-cloned in this environment)
- Required dataset: `mulmon_datasets/GQN/gqn_jaco/gqn_jaco_train.h5` and `gqn_jaco_test.h5`
- Required checkpoint: domain-specific `jaco_MulMON` checkpoint

## Local checkpoint audit
- Path: `MulMON_REPRODUCTION/logs/jaco_MulMON_log/saved_models/checkpoint-epoch3000.pth`
- SHA-256: `6790843ebc98a93d5865fe59471a0032f57ffc9411ca7417e8b43b24c1883c01`
- Epoch recorded: 4000 (filename says epoch3000)
- Architecture: MulMON Jaco variant; `latent_dim=16`, `view_dim=7`, 7 slots, 64x? decoder coord map 72x72, pixel_sigma 0.1
- Parameters: 38 state-dict entries (encoder/decoder/refine net)
- Checkpoint format: `{epoch, model, optimizer}` (no RNG state)

## Dataset audit
- `gqn_jaco_train.h5` / `gqn_jaco_test.h5`: NOT present in this environment.
- Only artifact available: `interp_views.npy` (500, 7) viewpoint trajectory sample.
- No scene images, no query views, no ground-truth reconstruction targets, no segmentation labels.

## Independence qualification
- Cannot verify train/test split exposure without dataset.
- Cannot verify scene overlap/duplication.
- Cannot perform held-out sequential evaluation.
- Therefore GQN-Jaco evaluation is BLOCKED_BY_DATA per protocol section 4.3.

## Segmentation limitation
- No ground-truth segmentation labels available; even if data were present, query reconstruction would be the primary endpoint.

## Stop condition
- Official dataset/checkpoint pair cannot support valid held-out sequential evaluation in this environment.
- M5 final decision: `M5_BLOCKED_BY_DATA`.
- No automatic switch to exposed CLEVR test populations as independent validation.
