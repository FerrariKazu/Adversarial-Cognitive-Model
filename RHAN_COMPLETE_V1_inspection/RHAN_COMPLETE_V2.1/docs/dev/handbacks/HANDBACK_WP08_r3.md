# HANDBACK WP08 r3 - AnyUp upsampler, DINOv3 adapter, encoder bench

Commit: `15c10a5` (review changes implemented on the approved design).

## Files changed
- `rhan/encoders/upsample.py`: `FeatureUpsampler`, `AnyUpAdapter`, `BilinearUpsampler`,
  `NearestUpsampler`, `upsample_features`, pinned AnyUp constants.
- `rhan/encoders/adapters.py`: table-driven `DINOV3_TABLE` (`DinoV3Spec`), `TimmDinoV3Adapter`,
  `build_encoder("dinov3", cfg)` behind `license_acknowledged`.
- `rhan/encoders/bench.py`: `benchmark_encoders`.
- `rhan/encoders/__init__.py`: exports.
- `rhan/orchestration/cfg_encoder_bench.py`, `stage_encoder_bench.py`: S13 extension stage (not wired).
- `pyproject.toml`: `encoders`/`all` now `timm>=1.0.20`; new optional `anyup` extra pinned to
  `git+https://github.com/wimmerth/anyup@1551eaa16b61600de78093c510005ae59ece8866`.
- `tests/synthetic/test_w8_{upsample,encoders,bench}.py`: new tests.
- `docs/dev/integration/INTEGRATION_WP08.md`; `docs/LICENSE_AND_DATA_RIGHTS.md` updated.

## Review changes addressed
1. No `torch.hub.load`: `AnyUpAdapter.load()` imports `anyup.model.AnyUp` directly; `anyup` is an optional
   extra pinned to the commit; weights are fetched by the adapter.
2. Weights URL `.../checkpoint_v2/anyup_multi_backbone.pth`, size 3,541,624, SHA-256
   `b6cc407da8986c7e5c9098e61f7531767a9aca8fff20a1bc6c99d488e61aac59`; size/SHA checked before use, fail
   closed (`IntegrityError`); loaded with `torch.load(..., weights_only=True)`; offline mode
   (`offline=True` or `HF_HUB_OFFLINE=1`) refuses network and uses only cached/local weights.
3. Test checks `AnyUp.forward` has `output_size` and `q_chunk_size` via `inspect.signature`; `anyup` is not
   installed here so this test is skipped (not exercised).
4. DINOv3 fetches only `model.safetensors` (never `pytorch_model.bin`) at pinned revision
   `c6a5fb7d12bbd3cf3b0079253141c3332aaed7da`. Minimum timm version stated: `1.0.20` (in extra).
   Adapter is table-driven: only the verified ViT-B/16 row is present; ViT-S/16 and ViT-L/16 are added as
   rows only when revisions are verified; ConvNeXt is a documented follow-up.
5. S11 is library-only (no stage). S13 is an extension stage like S10 (not in `run_all`); bench default is
   224 px, overridable. AnyUp default variant is `anyup_multi_backbone` (paper variant rejected because no
   checksum is pinned).
6. AnyUp WEIGHT licence is recorded as unresolved (code CC-BY-4.0, weights terms not stated); no CC-BY claim
   is made for the weights.

## Tests run
- `python3 -m pytest tests/synthetic/test_w8_upsample.py tests/synthetic/test_w8_encoders.py tests/synthetic/test_w8_bench.py -q`
  -> 16 passed, 1 skipped (AnyUp signature; anyup absent).
- Default identity hash test passed (`11b15c29bc4016d4`).

## Not exercised
- Real AnyUp weights/model, real DINOv3 weights and model, and any network download are NOT exercised in CI.
- `AnyUp.forward` signature at the pinned commit not verified here (anyup not installed).
- S13 not wired in `registry.py`/`configs.py`; tested with a synthetic PNG fixture and monkeypatched adapter.
- Bench open-set metric is a simple negative-max-probability AUROC baseline (reported as such), not a
  full S10 combined-detector score.

## Licences
- AnyUp code CC-BY-4.0; WEIGHTS licence UNRESOLVED (terms unstated) - do not claim CC-BY for weights.
- DINOv3 custom gated "DINOv3 License" (B-007), behind `license_acknowledged`; dataset-overlap audit open.
- DINOv2 ViT-B/14 weights previously listed apache-2.0; SHA-256 still unrecorded (B-005).

## Open questions
- Need verified revisions for DINOv3 ViT-S/16 and ViT-L/16 before adding those table rows.
- AnyUp weight licence remains unresolved; legal review needed before real use.
