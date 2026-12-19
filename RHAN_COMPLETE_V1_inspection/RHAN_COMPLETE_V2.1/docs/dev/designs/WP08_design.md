# WP08 design - AnyUp feature upsampler (S11) and encoder bench (S13) (D-180..189)

Status: DESIGN-FIRST. Awaiting "design approved" before implementation.

## Goal

A. S11: a `FeatureUpsampler` Protocol and an `AnyUpAdapter` that upsamples a coarse frozen-encoder feature grid to a finer grid, guided by the image. Upsampled features are DERIVED data: they never enter the ledger and carry the provenance label `UPSAMPLED`. The encoder stays frozen and the S0 cache is not modified.

B. S13: a report-only comparison of DINOv2 ViT-B/14 (current default, Apache-2.0) against DINOv3 ViT-B/16 (`facebook/dinov3-vitb16-pretrain-lvd1689m`, gated custom licence) through the same pipeline: features, linear head accuracy, open-set AUROC, cache size, extraction speed. No result changes the default encoder.

No claim that upsampling or DINOv3 improves results. No real-weight runs in the design. Default run identity hash unchanged.

## AnyUp: real API (read from the repository)

Repository: `https://github.com/wimmerth/anyup`
Licence of the code: CC-BY-4.0 (stated in `LICENSE` and `pyproject.toml`).
Pinned commit for this design: `1551eaa16b61600de78093c510005ae59ece8866` (release tag `checkpoint_v2`).

Classes and entry points (from `anyup/model.py` and `hubconf.py`):

- `anyup.model.AnyUp`: `nn.Module`. Constructor defaults: `input_dim=3`, `qk_dim=128`, `kernel_size=1`, `kernel_size_lfu=5`, `window_ratio=0.1`, `num_heads=4`, `init_gaussian_derivatives=False`, `use_natten=False`, `lfu_dim=None`.
- Hub entry points:
  - `anyup(use_natten=False, pretrained=True, device='cpu')` -> AnyUp trained on DINOv2 ViT-S/14 features (paper model).
  - `anyup_multi_backbone(use_natten=False, pretrained=True, device='cpu')` -> AnyUp trained on multiple backbones (default for unseen encoders).
- Forward call: `model.forward(image, features, output_size=None, vis_attn=False, q_chunk_size=None)` where:
  - `image`: `(B, 3, H, W)` float tensor (RGB, ImageNet-normalised by the caller).
  - `features`: `(B, C, h, w)` float tensor (coarse encoder features).
  - `output_size`: optional `(H_out, W_out)`; defaults to `image.shape[-2:]`.
  - returns: `(B, C, H_out, W_out)` float tensor (same channel count as `features`, no projection).
- Loading: `torch.hub.load("wimmerth/anyup", "anyup" | "anyup_multi_backbone", source="github", trust_repo=True, ...)` downloads code; weights come from the release URLs inside `hubconf.py`:
  - paper: `https://github.com/wimmerth/anyup/releases/download/checkpoint/anyup_paper.pth`
  - multi-backbone: `https://github.com/wimmerth/anyup/releases/download/checkpoint_v2/anyup_multi_backbone.pth`
- Memory note: the model itself is small (~0.88M params at qk=128). Cost scales with image size and `q_chunk_size`; use `q_chunk_size` for high resolutions on an 8 GB card.
- Weight terms: the repository shows CC-BY-4.0 for the CODE only. The WEIGHT terms are NOT stated. This stays UNRESOLVED in the handback (recorded in `LICENSING_DESIGN.md` row 5). The adapter ships code only; weights are fetched at run time by the user.

## Part A - FeatureUpsampler and AnyUpAdapter

New file: `rhan/encoders/upsample.py`.

- `FeatureUpsampler` (Protocol): any object with
  - `name: str`
  - `provenance: str` (always `"UPSAMPLED"` for implementations here)
  - `upsample(image, features, *, output_size=None, q_chunk_size=None) -> torch.Tensor`
  - `__call__` delegates to `upsample`.
  The protocol is runtime-checkable where practical.
- `AnyUpAdapter`:
  - `__init__(self, variant="anyup_multi_backbone", use_natten=False, device="cpu", model=None, pinned_commit=PINNED_ANYUP_COMMIT)`.
  - `model` may be injected for tests; otherwise the adapter does NOT load at construction time.
  - `load()` performs the lazy import / `torch.hub.load` (pinned to the commit above) and raises `DependencyUnavailable` with an actionable message if `anyup` / `torch.hub` cannot provide the model or the weights are absent.
  - `upsample(...)` calls `load()` on first use, runs the wrapped model in `torch.no_grad()`, and returns the tensor on the requested device.
  - `name = "anyup"` (or `"anyup_multi_backbone"`); `provenance = "UPSAMPLED"`.
- Deterministic stand-in for tests and CPU smoke (no network, no weights):
  - `BilinearUpsampler(name="bilinear")`: `F.interpolate(features, size=output_size or image.shape[-2:], mode="bilinear", align_corners=False)`. Ignores the image but keeps the shape contract. `provenance = "UPSAMPLED"`.
  - `NearestUpsampler` similarly with `mode="nearest"`.
- Helper: `upsample_features(image, features, upsampler, ...)` for call sites that want one line.
- Metadata: implementations expose `last_output_shape` for reporting. No provenance enum change is needed; `"UPSAMPLED"` is a metadata string, not an `OBSERVED` record.

Input / output contract:

- `image`: `(B, 3, H, W)` float.
- `features`: `(B, C, h, w)` float (callers reshape patch tokens `(B, N, D)` to `(B, D, side, side)` before calling; `side = image_size // patch_size`).
- `output_size`: optional `(H_out, W_out)`; default is the image size.
- output: `(B, C, H_out, W_out)` float, same dtype as `features` (float32 on CPU smoke).

Provenance / cache rules:

- Upsampled tensors are DERIVED. They are never written to the S0 feature store and never enter the ledger.
- The S0 cache is untouched: the adapter has no reference to a `FeatureStoreWriter` or store root.
- The encoder stays frozen; the adapter holds no encoder parameters and performs no training.

## Part B - DINOv3 adapter plan

File: `rhan/encoders/adapters.py` (extended, not replaced).

Constants:

- `DINOV3_B16_TIMM = "vit_base_patch16_dinov3.lvd1689m"`
- `DINOV3_B16_REPO = "timm/vit_base_patch16_dinov3.lvd1689m"`
- `DINOV3_B16_REVISION = "c6a5fb7d12bbd3cf3b0079253141c3332aaed7da"` (40 characters, from the Hugging Face model API)
- `DINOV3_B16_PATCH = 16`

New class `TimmDinoV3Adapter(EncoderAdapter)`:

- Same weight resolution and SHA-256 logic as `TimmDinoV2Adapter`, using `cfg.weights_file` / `hf_hub_download(repo, "model.safetensors", revision=...)`.
- `cfg.name` defaults to `DINOV3_B16_TIMM`; `cfg.hf_repo` defaults to `DINOV3_B16_REPO`; `cfg.revision` defaults to `DINOV3_B16_REVISION`; `cfg.image_size` default 224 (518 is not required for the bench; the adapter accepts any multiple of 16).
- `num_prefix_tokens` for this model is 5 (1 CLS + 4 register tokens). `tokens()` returns `cls = t[:, 0]`, `patches = t[:, 5:]`.
- `get_intermediate_layers` is NOT available on this timm model. If `cfg.intermediate_layers` is non-empty, the adapter raises `ConfigError` rather than silently ignoring it.
- `pos_embed` is absent (RoPE), so the resampling branch is skipped.
- `encoder_id` includes the patch size so cache keys differ: `f"{cfg.name}@{cfg.revision[:12]}#p{patch}#{weights_sha256[:12]}"`.

Licence gating:

- `build_encoder("dinov3", cfg)` keeps the existing `LicenseReviewRequired` check: if `cfg.license_acknowledged` is False, it raises `LicenseReviewRequired` with the B-007 message.
- If acknowledged, it constructs `TimmDinoV3Adapter(cfg)` instead of the current `NotImplementedError`. Other review-required kinds keep `NotImplementedError`.
- `license_acknowledged` is set only by the user in their run config. No code path sets it to True.

Cache keys:

- `FeatureStoreWriter` already refuses a store whose `encoder_id` or `preprocess_id` differs. The DINOv3 adapter's `encoder_id` differs by name, revision and patch size, so a DINOv3 run cannot overwrite a DINOv2 store even if the root path is shared. The bench still uses separate store roots per encoder as a belt-and-braces rule.

## Part C - Encoder bench (S13)

New files:

- `rhan/encoders/bench.py`: library runner.
- `rhan/orchestration/cfg_encoder_bench.py`: `EncoderBenchConfig(BaseConfig)`.
- `rhan/orchestration/stage_encoder_bench.py`: `run_s13(ctx) -> StageOutcome`.

`EncoderBenchConfig` fields:

- `encoders: Tuple[str, ...] = ("dinov2-b14",)` (kinds understood by `build_encoder`).
- `license_acknowledged: bool = False` (applies to review-required kinds; set by the user).
- `image_size: int = 224`
- `patch_size_override: int = 0` (0 = adapter default)
- `n_boot: int = 300`
- `measure_speed: bool = True`
- `run_openset: bool = True`
- `train: Dict[str, Any] = field(default_factory=dict)` (used for the S1 linear head)

Library runner `benchmark_encoders(...)`:

- Signature: `benchmark_encoders(encoders, datasets, *, seed, n_boot=300, train_cfg=None) -> Dict[str, Any]`, where `encoders` is a sequence of `(name, EncoderAdapter)` and `datasets` maps encoder name to `(id_viewdata, ood_viewdata_or_None)`.
- For each encoder, in order:
  1. Record `encoder_id`, `patch_size`, `image_size`.
  2. Measure feature extraction throughput on the provided data (or report `None` if timings are not supplied).
  3. Train the same S1 linear head configuration on `cls` features (TRAIN rows) and report DEV accuracy and NLL.
  4. If OOD data and `run_openset` are available, compute the open-set AUROC (known DEV vs novel) with the combined scorer.
  5. Record cache size: bytes of one shard's arrays divided by rows, and total rows.
- Output: `{"encoders": {name: {...}}, "comparison": {...}, "notes": [...]}`. Metric names promised to tests and gates:
  - `extraction_seconds_per_1000`
  - `cache_bytes_per_row`
  - `s1_dev_accuracy`
  - `s1_dev_nll`
  - `openset_auroc` (when OOD data exists)
- The runner never changes `DataConfig.encoder` or any default. It is report-only.

Stage `run_s13(ctx)`:

- Requires S0 (and S10-style OOD ViewData when available).
- For each configured encoder kind:
  - Build an `EncoderConfig` with `license_acknowledged=cfg.license_acknowledged`.
  - Call `build_encoder`; if `LicenseReviewRequired` or `NotImplementedError` is raised, record the encoder as blocked and continue to the next encoder. The stage itself returns `StageStatus.BLOCKED` only if NO encoder could run.
- Extract features for each runnable encoder using `extract_features` on a seeded subsample of S0 rows (bounded so the stage stays under 3 GB). Train the S1 head and, when OOD data exists, compute open-set AUROC.
- Write `encoder_bench.json` and return `StageOutcome` with the metric names above.
- Invariants: `default_encoder_unchanged` (the stage never writes to `DataConfig` or run config), `no_cache_overwrite` (each encoder uses its own store root), `licence_gated` (a review-required kind without acknowledgement is recorded as blocked, not run).

S11 stage decision:

- S11 is primarily a LIBRARY deliverable (the adapter is used by S2 masks and replay overlays). A separate report-only stage `run_s11` is OPTIONAL and is not required for the core pipeline. If Claude wants a stage, it lives in `rhan/orchestration/stage_upsampling.py` with config `UpsamplingConfig` and runs the adapter on synthetic tensors only; it has no upstream dependency beyond S0 when real features are present. The design recommends library-first and defers the stage decision to Claude.

## Part D - Invariants and tests (write first after approval)

Tests (new files, none edit existing tests):

1. `tests/synthetic/test_w8_upsample.py`
   - Protocol + `BilinearUpsampler`/`NearestUpsampler`: output shape `(B,C,H_out,W_out)`, dtype preserved, determinism (same input -> identical output), `provenance == "UPSAMPLED"`.
   - `AnyUpAdapter` with no model and no `anyup` module raises `DependencyUnavailable` on `upsample` (monkeypatch `sys.modules` to remove `anyup`).
   - Injected stand-in model is called with `(image, features, output_size=...)` and its output returned.
   - S0 cache untouched: hash a temp feature store before and after upsampling; assert equality.
2. `tests/synthetic/test_w8_encoders.py`
   - `TimmDinoV3Adapter` refuses without `license_acknowledged` (`LicenseReviewRequired`).
   - `build_encoder("dinov3", cfg)` with acknowledgement constructs an adapter (weights may be unavailable in CI; construction with `random_init`-style local path is not supported for DINOv3, so the test uses a monkeypatched `timm.create_model` or marks real-weights).
   - Cache keys differ: two `FeatureStoreWriter` instances with DINOv2 and DINOv3 encoder ids raise or differ; assert `encoder_id` strings differ and include patch size for DINOv3.
   - Nothing in `rhan/` imports `dinov3`, `anyup`, or `facebook` at module import time (grep-based invariant test).
3. `tests/synthetic/test_w8_bench.py`
   - `benchmark_encoders` on a synthetic fixture (two adapters, small arrays) emits `s1_dev_accuracy`, `s1_dev_nll`, `cache_bytes_per_row` for each encoder.
   - Stage runner `run_s13` on a minimal run directory returns a `StageOutcome` whose metrics contain the promised names (blocked encoders are recorded, not crashed).
4. Identity hash unchanged: default `RunConfig().identity_hash() == "11b15c29bc4016d4"`.

Optional real-weights test (`@pytest.mark.gpu_weights`, env-gated): load AnyUp multi-backbone and DINOv3 (with acknowledgement) and check output shape on a 518 px image. Reported separately, not in the default suite.

## Compute / memory (RTX 4060, 8 GB)

- AnyUp multi-backbone is ~0.88M parameters; upsampling a 518 px image from a 37x37 grid is the dominant cost. Use `q_chunk_size` (e.g. 256 or 512) to bound memory. The adapter defaults to `q_chunk_size=None` and documents the memory risk.
- DINOv3 ViT-B/16 at 224 px produces 196 patches; at 518 px it would produce 1024 patches and roughly 4x the DINOv2 patch count. The bench defaults to 224 px to stay inside 8 GB and 3 GB host RAM.
- The bench subsamples S0 rows (default 2000) before training the S1 head and computing AUROC.

## Risks

- AnyUp weight licence is unresolved (code CC-BY-4.0, weight terms unstated). The adapter fetches weights only at run time and the handback records this as unresolved; no weights are committed.
- DINOv3 is gated with a custom licence (B-007). The adapter refuses to load without `license_acknowledged=True`; the bench records blocked encoders instead of failing.
- DINOv3's timm model has no `get_intermediate_layers`; stages that need intermediate CLS (none in S0-S4) cannot use it. This is documented, not hidden.
- AnyUp expects `(B, C, h, w)` features; callers must reshape patch tokens. The protocol documents this so a caller cannot pass `(B, N, D)` by mistake.
- The bench is report-only: it never updates defaults, configs, or the manifest's identity hash.

## Open questions for Claude

1. S11 stage vs library: this design recommends library-first (adapter used by S2 and replay) and leaves the optional stage to Claude. Confirm or request a stage.
2. S13 stage in the core pipeline: should it be an extension stage like S10 (not in `run_all`) or a standalone script? Recommendation: extension stage, consistent with S10.
3. DINOv3 image size for the bench: 224 px (safe) vs 518 px (matches DINOv2 but ~4x patches). Recommendation: 224 px default, overridable.
4. AnyUp variant default: `anyup_multi_backbone` (generalises to unseen encoders) vs `anyup` (paper model, trained on DINOv2 ViT-S/14). Recommendation: multi-backbone for S2 masks, because the encoder is DINOv2 ViT-B/14, not ViT-S/14.