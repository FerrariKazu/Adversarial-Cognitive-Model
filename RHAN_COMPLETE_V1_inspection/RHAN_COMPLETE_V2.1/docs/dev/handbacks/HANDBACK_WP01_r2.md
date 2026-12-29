# HANDBACK WP01 r2 - Real-IAD dataset adapter (review fixes)

## Files changed
- `rhan/datasets/realiad.py` - empty-category check per file.
- `rhan/datasets/realiad_eval.py` - ADEval CLI wrapper via subprocess, `write_adeval_pickle` helper.
- `rhan/datasets/__init__.py` - exports.
- `tests/unit/test_realiad.py` - 17 tests (added fuiad 0.0/0.1/0.2/0.4 cases).
- `rhan/storage/base.py` - `realiad` DatasetRights entry (unchanged from WP01).

## Public API
Unchanged from WP01; `evaluate_with_adeval(result_pkl, sample_key_pattern=...)`, `write_adeval_pickle`.

## Tests
Command: `python3 -m pytest tests/unit/test_realiad.py -q -p no:cacheprovider`
Result: 17 passed.
Identity hash (default `RunConfig`): `11b15c29bc4016d4` (unchanged).

## Not exercised
- No real Real-IAD data present; reader validated against fixtures only.
- ADEval not installed; wrapper raises `DependencyUnavailable`.

## Pre-existing failures (not caused by this WP)
- `tests/integration/test_export.py` (3 tests) - withheld-report mismatch.
- `tests/integration/test_preflight.py::test_upload_rights_are_reported_for_the_dataset_in_use` - co3d rights wording.
- `tests/integration/test_examples_scripts.py::test_the_scripts_directory_is_exactly_the_documented_set` - extra scripts.
- Spawn/multi-GPU tests needing more than one CUDA device.

## Open questions
None.