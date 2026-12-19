# HANDBACK WP04 r3 - packaging / CI review fixes

Commits: `3619390` (review fixes), `11ac9ac` (delete old library workflow copies).

## Files
- Added repo-root `.github/workflows/ci.yml` and `.github/workflows/release-build.yml`; deleted the two copies under the library dir (no diverging copies).
- Root CI: installs CPU torch from `https://download.pytorch.org/whl/cpu` before building/installing the wheel, documented in the step comment.
- `pyproject.toml`, `rhan/__init__.py`, `rhan/cli_main.py`, `rhan/diagnostics/doctor.py`, `scripts/check_wheel_clean.py` (packaging/doctor review fixes already in the tree).

## Tests run
Focused checks only in this environment (GitHub Actions not run here):
- `tests/unit/test_manifest.py` after manifest regeneration (see final commit).
- No test files were edited for the six pre-existing failures below.

## Pre-existing failures (pristine `rhan-exp`) - root-cause triage
1. `tests/integration/test_examples_scripts.py::test_the_scripts_directory_is_exactly_the_documented_set`: `scripts/` has 4 extra `.py` files not in the test's hard-coded set: `check_wheel_clean.py`, `loopmap_probe.py`, `make_rhan_v13_architecture.py`, `make_rhan_v13_architecture_v2.py`.
2. `tests/integration/test_preflight.py::test_upload_rights_are_reported_for_the_dataset_in_use`: `rhan/storage/base.py` sets `co3d` `allow_derived_upload=True`; the test expects `None` / "NOT reviewed".
3-5. `tests/integration/test_export.py` (3 tests): same `co3d` `allow_derived_upload=True` entry makes co3d-derived artifacts exported instead of withheld/unreviewed.
6. `tests/integration/test_cli.py::test_a_filled_template_changes_the_verdicts_but_a_smoke_run_still_produces_no_evidence`: G1/G10 report PASS instead of BLOCKED in this baseline (gate status does not appear blocked by the open blockers).
   Also observed on this CPU-only host: `test_preflight_passes_on_a_cpu_for_the_smoke_config_and_fails_when_the_gpus_expected_are_missing` fails because the GPU failure line lacks the "2 expected" wording; likely environment-specific, not edited.

## Not exercised
- GitHub Actions not run here; workflow syntax provided. Wheel build/check not re-run in this session.

## Licences
No new dependency, model or dataset. No licence field added to pyproject (owner undecided).

## Open questions
Owner to decide per pre-existing test (do not edit tests).
