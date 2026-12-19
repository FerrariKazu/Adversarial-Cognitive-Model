# HANDBACK WP08 r4 - AnyUp upsampler, DINOv3 adapter, encoder bench

Commit: `a78b276` (review round 3 fixes).

## Files changed
- `rhan/encoders/bench.py`: `_split_rows` now uses `stratified_partition` on whole sequences
  (TRAIN 0.60 / DEV 0.40, salt mixes the seed) via `indices_for`; no per-row random split.
  Comparison key renamed to `highest_s1_dev_accuracy_on_this_subsample`.
- `rhan/orchestration/stage_encoder_bench.py`: seeded class-stratified subsample via
  `derive_seed("w8-s13-subsample", seed)` replacing `items[:cfg.max_rows]`; records
  `subsample_rows_per_class`; report and output state plainly that S13 has no OOD source
  (`ood_viewdata=None`), so open-set AUROC is absent in S13.
- `rhan/encoders/upsample.py`: `_ensure_weights` verifies the cached/local file once (download
  path verifies the temp file once before atomic rename).
- `tests/synthetic/test_w8_bench.py`: sequence-leakage test, stratified subsample/counts test,
  absent-open-set note assertion, renamed key.
- `tests/synthetic/test_w8_upsample.py`: single-verify test; AST/runtime test that `anyup` is
  imported only inside `load()` and not in the `all` extra.
- `tests/unit/test_features.py`: authorised edit only. Kept both `LicenseReviewRequired` checks,
  replaced the stale dinov3 `NotImplementedError` assertion with
  `build_encoder("vjepa2.1", EncoderConfig(license_acknowledged=True))` raising `NotImplementedError`.

## Review changes addressed
1. Stale `test_dinov3_and_vjepa_refuse_without_licence_review` assertion updated as authorised.
2. Bench train/dev split is now sequence-disjoint; test proves rows of one sequence are never on
   opposite sides.
3. S13 subsample is seeded and class-stratified; per-class row counts are recorded. The report
   states that open-set AUROC is absent because no OOD source is wired.
4. `_ensure_weights` verifies once; comparison key renamed; new import/extra test.

## AnyUp open item result
- `pip install "git+https://github.com/wimmerth/anyup@1551eaa16b61600de78093c510005ae59ece8866"`
  FAILS at the pinned commit: the repo has no `setup.py` or `pyproject.toml`.
- A scratch clone checked out at the pinned commit on `PYTHONPATH` imports `anyup.model` and
  verifies: `AnyUp.__init__(use_natten=False)` constructs;
  `AnyUp.forward(self, image, features, output_size=None, vis_attn=False, q_chunk_size=None)`;
  the checked-in `anyup_multi_backbone.pth` loads with `weights_only=True`, `strict` state-dict
  match (0 missing, 0 unexpected) and one forward pass returns `(1, 8, 16, 16)`.
- With that source on `PYTHONPATH`, the previously skipped test
  `test_anyup_forward_signature_at_pinned_commit` PASSES, and `AnyUpAdapter` real-weight upsample
  works. No network was used in unit/synthetic tests; CI still skips without `anyup`.

## Tests run
- `python3 -m pytest -q tests/unit/test_features.py::test_dinov3_and_vjepa_refuse_without_licence_review tests/synthetic/test_w8_bench.py tests/synthetic/test_w8_upsample.py tests/synthetic/test_w6_looped.py tests/synthetic/test_converse.py`
  -> 59 passed, 1 skipped (AnyUp signature; `anyup` absent in normal environment).
- `PYTHONPATH=/tmp/anyup-repo python3 -m pytest -q tests/synthetic/test_w8_upsample.py::test_anyup_forward_signature_at_pinned_commit`
  -> 1 passed.
- `tests/unit` (excluding `test_spawn*`, two-GPU tests) -> all passed except the 2 manifest tests,
  which fail only because the manifest is regenerated after these commits.
- `tests/synthetic` full -> 3 pre-existing CUDA/CPU device-mismatch failures
  (`test_w1_representations.py` x2, `test_w2_reliability.py` x1) in untouched files; no WP08 failure.

## Not exercised / open questions
- `pip install` of the pinned AnyUp commit is not possible as-is (no packaging metadata). Need a
  decision: vendor a tiny loader, use a source checkout path, or add packaging upstream.
- Real DINOv3 weights/model still not exercised; S12/S13 still not wired into central configs.
- AnyUp weight licence remains unresolved; do not claim CC-BY for weights.

## Licences
No new dependency/model/vendored file. AnyUp code CC-BY-4.0, weights terms unresolved; DINOv3
remains licence-gated (B-007).
