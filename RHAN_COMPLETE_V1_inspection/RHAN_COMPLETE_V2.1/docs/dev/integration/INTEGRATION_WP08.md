# INTEGRATION_WP08 - AnyUp feature upsampler (S11 library) and encoder bench (S13 extension)

## Modules
- `rhan/encoders/upsample.py`: `FeatureUpsampler`, `AnyUpAdapter`, `BilinearUpsampler`,
  `NearestUpsampler`, `upsample_features`, `PINNED_ANYUP_COMMIT`, `ANYUP_WEIGHTS_URL/SHA256/SIZE`.
- `rhan/encoders/adapters.py`: `DINOV3_TABLE`, `DinoV3Spec`, `TimmDinoV3Adapter`,
  `build_encoder("dinov3", cfg)` (requires `license_acknowledged=True`).
- `rhan/encoders/bench.py`: `benchmark_encoders`.
- `rhan/orchestration/cfg_encoder_bench.py`, `stage_encoder_bench.py`: `EncoderBenchConfig`, `run_s13`.

## Wiring notes (central/frozen files NOT edited here)
- S11 is library-only; no stage, no `registry.py`/`configs.py` entry.
- S13 is an extension stage like S10 (not in `run_all`). Claude should add `S13` to
  `EXT_STAGE_CONFIGS` in `rhan/orchestration/configs.py` and register `run_s13` in `registry.py`
  with upstream `S0` (and optional OOD ViewData) after review.
- `EncoderBenchConfig.image_size` default is 224 (overridable, e.g. 518). AnyUp default variant is
  `anyup_multi_backbone`; the paper variant is rejected because no checksum is pinned.
- Bench train/dev uses the S1-style sequence-disjoint `stratified_partition`, and the S13 subsample
  is seeded and class-stratified (`subsample_rows_per_class` recorded). `benchmark_encoders` names
  its comparison key `highest_s1_dev_accuracy_on_this_subsample`.
- S13 has no OOD source wired (`ood_viewdata=None`), so the report states plainly that open-set AUROC
  is absent in S13.
- The pinned `anyup` git commit has no `setup.py` / `pyproject.toml`, so `pip install` of that commit
  fails; a checked-out source tree at the pinned commit on `PYTHONPATH` imports `anyup.model` and was
  verified against the real pinned checkpoint (see `HANDBACK_WP08_r4.md`).
- `AnyUpAdapter` never writes to the S0 store or ledger; `provenance="UPSAMPLED"` is metadata only.
  Upsampled tensors are derived and must stay out of the evidence ledger.
- DINOv3 rows are table entries in `DINOV3_TABLE`; only verified revisions may be added.
  `timm>=1.0.20` is required; `encoders` extra pins it, `anyup` extra pins the git commit.
- DINOv3 `encoder_id` includes `#p16#` and the pinned revision prefix, so its cache key cannot collide
  with DINOv2; `FeatureStoreWriter` also refuses an existing store with a different id.

## Licence
AnyUp code CC-BY-4.0; AnyUp weights terms UNRESOLVED. DINOv3 is custom-licensed/gated (B-007).
