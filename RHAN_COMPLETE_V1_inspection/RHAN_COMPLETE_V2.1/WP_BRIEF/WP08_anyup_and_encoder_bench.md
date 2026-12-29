# WP08 - AnyUp feature upsampler (S11) and encoder bench (S13) (D-180..189) - DESIGN-FIRST

Read first: `00_MASTER_BRIEF.md`; `rhan/encoders/{adapters,extract,feature_store,preprocess}.py` (note `LicenseReviewRequired` and the `_NEEDS_REVIEW` table); `rhan/objects/` (mask/slot head);
`rhan/replay/` (overlays). The AnyUp repository is `github.com/wimmerth/anyup` (the repo page shows CC-BY-4.0; the weight terms are NOT stated there - record this as UNRESOLVED in the handback, do not assume).

## Goal
A. **S11 AnyUp adapter**: a `FeatureUpsampler` Protocol and an `AnyUpAdapter` that upsamples the frozen DINOv2 patch grid (37x37 at 518 px) to a finer grid, guided by the image, so object masks, localisation overlays and (later) small-defect
   localisation get better resolution. Upsampled features are DERIVED data: they never enter the ledger and are labelled `UPSAMPLED` in provenance metadata; the encoder stays frozen; the S0 cache is not modified.
B. **S13 encoder bench**: a report-only comparison of DINOv2 ViT-B/14 (current default, Apache-2.0) against DINOv3 ViT-B/16 (`facebook/dinov3-vitb16-pretrain-lvd1689m`, gated custom licence; owner has requested access) through the
   SAME pipeline: S0 features -> S1 linear head accuracy, S10 AUROC (known vs novel), cache size, extraction speed on the 4060. DINOv3 uses patch size 16, so grid shapes and cache keys differ: nothing may overwrite DINOv2 caches
   (cache key includes encoder name + revision + patch size). No result may change the default encoder.

## DESIGN-FIRST checkpoint
`docs/dev/designs/WP08_design.md`: read the AnyUp repo first and state its real API (class names, how to load, input/output shapes, checkpoint source and licence), pin a commit; interfaces; how S11 is invoked (stage vs library
function); memory on the 4060; how the bench keeps pipelines identical; the DINOv3 adapter plan (must go through `LicenseReviewRequired` with `license_acknowledged=True` set by the user, never by code). STOP for "design approved".

## Tests (after approval; write first)
Protocol + adapter with a deterministic stand-in upsampler (nearest/bilinear) on synthetic grids: shapes, dtype, determinism, provenance label, S0 cache untouched (hash before/after); missing AnyUp -> `DependencyUnavailable`; DINOv3 adapter refuses
without acknowledgement; cache keys differ between encoders; bench runner on the synthetic fixture emits the manifest metrics; nothing in `rhan/` imports DINOv3/AnyUp at module import time.
An OPTIONAL real-weights test (`@pytest.mark.gpu_weights`, env-gated) is reported separately.

## Out of scope
Changing the default encoder; training an upsampler; any DINOv3 download without the owner's acknowledgement in the run config.
