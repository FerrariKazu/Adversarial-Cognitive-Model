# RHAN_M5_DATA_ACQUISITION_RECOVERY_REPORT

## Decision label
`DATA_ACQUISITION_RECOVERED`

Both required dependencies for the original M5 GQN-Jaco benchmark are now present and validated in this environment: the official GQN-Jaco HDF5 dataset and a compatible pretrained MulMON Jaco checkpoint. No training or fine-tuning was performed.

## 1. Previous attempt audit

Source of prior limitation: `RHAN_M5_DATA_AND_CHECKPOINT_AUDIT.md`.

- Dataset status recorded there: `gqn_jaco_train.h5` / `gqn_jaco_test.h5` were not present; only `interp_views.npy` (500, 7) was available.
- No scene images, query views, reconstruction targets, or segmentation labels were available.
- The recorded failure mode was environmental/data absence, not a documented network download attempt or dependency error.
- The local checkpoint was already present and hashed (`6790843ebc98a93d5865fe59471a0032f57ffc9411ca7417e8b43b24c1883c01`).

## 2. Download attempts

### 2.1 Environment preparation
- `gdown` was not initially installed in the project virtualenv.
- Installed successfully with `pip install gdown` (version 6.5.2). Network access was available.

### 2.2 Dataset download
Command:
```bash
python -m gdown "https://drive.google.com/uc?id=1ekKa8gCaeqSG0yhr8j6ppR4eCZHECipA" -O /tmp/scratchpad/gqn_download/gqn_jaco.zip
```
Outcome: success. Google Drive confirmation/redirect was handled automatically by `gdown`.

Archive:
- Path: `/tmp/scratchpad/gqn_download/gqn_jaco.zip`
- Size: 743,366,603 bytes
- SHA-256: `f1a053d6539b2b3db66244a8909420c0a4cca816afd0537908b38a4171931eda`
- Type: gzip-compressed tar archive (despite `.zip` name)

### 2.3 Pretrained-model download
Command:
```bash
python -m gdown "https://drive.google.com/uc?id=1qc7uBHHxPmQe7qZJhtnh6SWwojT4pScj" -O /tmp/scratchpad/pretrained_download/pretrained.zip
```
Outcome: success.

Archive:
- Path: `/tmp/scratchpad/pretrained_download/pretrained.zip`
- Size: 16,005,091 bytes
- SHA-256: `50bed1aacf8b692fa4edbc8f24d3407cc3b6ded13ef8f3283de274af51c6c025`
- Type: gzip-compressed tar archive

## 3. Dataset archive inspection and extraction

Archive listing:
```text
./gqn_jaco/
./gqn_jaco/gqn_jaco_test.h5
./gqn_jaco/gqn_jaco_train.h5
```

Extracted to:
`MulMON_REPRODUCTION/mulmon_datasets/GQN/gqn_jaco/`

Extracted files:
| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `gqn_jaco_train.h5` | 2,704,902,048 | `09303268b154c082acb2047cac35204f2bccff7df565a27e646616566555a1dc` |
| `gqn_jaco_test.h5` | 540,982,048 | `12a1613ebbc73f09fba5a1a860181d21d4fb4698fbfb714a5c6c2a6a287a86aa` |

Archive integrity: `tar -tzf` and `tar -xzf` completed successfully; extracted sizes match archive metadata.

## 4. Dataset verification

HDF5 structure:
- Keys: `images`, `viewpoints`
- Attributes: none

Train split:
- `images`: shape `(5000, 11, 64, 64, 3)`, dtype `float32`, value range `[0, 1]`
- `viewpoints`: shape `(5000, 11, 7)`, dtype `float32`

Test split:
- `images`: shape `(1000, 11, 64, 64, 3)`, dtype `float32`, value range `[0, 1]`
- `viewpoints`: shape `(1000, 11, 7)`, dtype `float32`

Interpretation:
- 5,000 training scenes and 1,000 test scenes.
- 11 views per scene.
- 64x64 RGB images.
- 7-dimensional viewpoint vectors.
- No ground-truth segmentation labels or scene metadata are stored in the HDF5 files.

Loader compatibility:
- `data_loader.getGqnH5.GqnDataset` and `distributed_loader` load both splits successfully.
- One sampled item returns image tensor `[11, 3, 64, 64]` and viewpoint tensor `[11, 7]`.
- Existing MulMON GQN-Jaco path convention is satisfied: `mulmon_datasets/GQN/gqn_jaco/gqn_jaco_{train,test}.h5`.

## 5. Pretrained checkpoint inventory

Archive contents:
```text
./logs/
./logs/aug_MulMON_log/saved_models/checkpoint-epoch2000.pth
./logs/aug_MulMON_log/interp_views.npy
./logs/mv_MulMON_log/saved_models/checkpoint-epoch2000.pth
./logs/mv_MulMON_log/interp_views.npy
./logs/jaco_MulMON_log/saved_models/checkpoint-epoch3000.pth
./logs/jaco_MulMON_log/interp_views.npy
```

Jaco checkpoint:
- Path in archive: `logs/jaco_MulMON_log/saved_models/checkpoint-epoch3000.pth`
- SHA-256: `6790843ebc98a93d5865fe59471a0032f57ffc9411ca7417e8b43b24c1883c01`
- Format: `{epoch, model, optimizer}`
- Recorded epoch field: `4000` (filename says epoch 3000)
- No RNG state is stored.
- This hash matches the checkpoint already recorded in `RHAN_M5_DATA_AND_CHECKPOINT_AUDIT.md`.

## 6. Checkpoint compatibility assessment

Verified against `MulMON_REPRODUCTION/models/mulmon.py` and `models/modules.py`.

Required configuration for compatibility:
- `DATA_TYPE = gqn_jaco`
- `image_size = [64, 64]`
- `num_slots = 7`
- `v_in_dim = 7`
- `view_dim = 7`
- `latent_dim = 32`
- `pixel_sigma = 0.1`
- `WORK_MODE = testing` (for evaluation)

Architecture/parameter evidence:
- `lmbda0`: `(1, 64)` -> `2 * latent_dim = 64` -> `latent_dim = 32`
- `decoder.coord_map_const`: `(1, 2, 72, 72)` -> 64 + 8 coordinate map
- `decoder.convs.0.weight`: `(32, 34, 3, 3)` -> `latent_dim + 2 = 34`
- `refine_net.fc_out.weight`: `(64, 128)` -> `2 * latent_dim = 64`
- `view_encoder.0.weight`: `(128, 7)` -> `v_in_dim = 7`
- `view_encoder.2.weight`: `(7, 128)` -> `view_dim = 7`
- `projector.0.weight`: `(512, 39)` -> `latent_dim + view_dim = 32 + 7 = 39`
- `projector.2.weight`: `(32, 512)` -> `latent_dim = 32`
- 38 state-dict entries, covering encoder, decoder, refinement network, view encoder, projector, and `lmbda0`.

Compatibility result:
- `load_state_dict(..., strict=True)` succeeded with zero missing and zero unexpected keys.
- A CPU smoke test calling `MulMON.predict()` on 2 test scenes completed successfully using the loaded checkpoint.
- The checkpoint is therefore compatible with the existing MulMON implementation when configured with `latent_dim=32`.

Important configuration note:
- Some repository scripts default to `latent_dim=16` (for example `scripts/train_jaco.sh`), but the Jaco checkpoint requires `latent_dim=32`, as used by `scripts/eval_jaco.sh` and `scripts/demo_jaco.sh`. Any M5 benchmark must use `latent_dim=32`.

## 7. Remaining blockers and limitations

- No ground-truth segmentation labels exist in the HDF5 data. Query reconstruction remains the primary evaluation endpoint, consistent with the prior audit.
- The checkpoint filename (`checkpoint-epoch3000.pth`) disagrees with its stored epoch field (`4000`). This is a provenance inconsistency, not a loading blocker.
- The checkpoint stores no RNG state.
- No training or fine-tuning was performed; the benchmark must use the acquired checkpoint as-is.
- The dataset and checkpoint are the authors' distributed Jaco distribution; no independent DeepMind GQN-Jaco distribution was used or needed.

## 8. Recommendation

The original M5 benchmark can now proceed under its already-defined protocol. The dataset and checkpoint are both obtained and validated, and loader compatibility has been confirmed. The M5 experimental protocol, evaluation thresholds, baselines, and split definitions remain unchanged.

## Checks performed

- Programmatic `gdown` download of both Google Drive archives: success.
- Archive integrity and listing: success.
- SHA-256 hashing of archives and extracted files: recorded above.
- HDF5 key/shape/dtype/range inspection: success.
- `distributed_loader` / `DataLoader` smoke test: success.
- Checkpoint strict `load_state_dict`: success.
- `MulMON.predict()` CPU smoke test on 2 test scenes: success.
- No Git commits were made.
