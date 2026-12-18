# HANDBACK WP01 - Real-IAD dataset adapter

## Files added
- `rhan/datasets/realiad.py` - `RealIADIndex`, `RealIADEntry`, `RealIADError`, `SAMPLE_KEY_RE`, `iter_category_batches`
- `rhan/datasets/realiad_fixture.py` - `make_fake_realiad`
- `rhan/datasets/realiad_eval.py` - `evaluate_with_adeval`
- `tests/unit/test_realiad.py` - 15 tests
- `docs/dev/handbacks/HANDBACK_WP01.md`

## Files changed
- `rhan/datasets/__init__.py` - exports
- `rhan/storage/base.py` - one `DatasetRights` entry: `realiad`, licence `CC BY-NC-SA 4.0`, `allow_derived_upload=None` (unreviewed)
- `IMPLEMENTATION_MANIFEST.md`, `MANIFEST.sha256` - regenerated (364 files)

## Public API
- `RealIADIndex.from_json_dir(root, resolution, setting)` -> index
- `RealIADEntry(category, sample_key, camera, path, mask_path, status, defect_code, split)`
- `index.categories()`, `index.samples(category)`, `index.view_paths(sample)`
- `iter_category_batches(index, category, batch, resume_from=None)`
- `make_fake_realiad(tmp_dir, categories=3, samples=4, views=3, resolution="realiad_1024", inject_leakage=False, noisy_train=False)`
- `evaluate_with_adeval(result_pkl, sample_key_pattern=...)`

## Config fields / defaults
None (reader only).

## Tests
Command: `python3 -m pytest tests/unit/test_realiad.py -q -p no:cacheprovider`
Result: 15 passed. Full unit suite: 413 passed, 20 failed (all pre-existing spawn/CUDA tests).

## Not exercised
- No real Real-IAD data present on this machine; reader validated against fixtures only.
- ADEval not installed; wrapper raises `DependencyUnavailable`.
- No feature extraction, splits for gates, thresholds, or defect-decision head.

## Licences
Real-IAD: CC BY-NC-SA 4.0, research only, unreviewed derived upload.

## Known limitations
- `status` is "OK"/"NG"; `defect_code` is the anomaly class or None.
- `resume_from` is in batches (entries = resume_from * batch).
- Normal-only invariant applies to mv, sv, and fuiad 0.0; fuiad 0.1/0.2/0.4 may contain NG in train.

## Open questions
None.