# HANDBACK WP04 r2 - Packaging, entry points, doctor, CI (review fixes)

## Files changed
- `pyproject.toml` - dynamic version, extras per LICENSING_DESIGN.md section 5, package-data for stage1b fixtures + viewer assets, `all` extra (excludes `llama-cpp-python`).
- `rhan/cli_main.py` - `KeyboardInterrupt` handling, doctor network opt-in.
- `rhan/diagnostics/doctor.py` - network opt-in, `mem_get_info`, `TemporaryDirectory`, dead code removal.
- `scripts/check_wheel_clean.py` - expected-resource checks.
- `.github/workflows/ci.yml` (lib copy) and `../../.github/workflows/` (root copy) - `defaults.run.working-directory`.
- `rhan/replay/recorder.py`, `rhan/replay/viewer_assets/app.js` - `license_tag` rendering.
- `rhan/__init__.py` - version single source of truth `2.1.0`.

## Public API
Unchanged from WP04.

## Tests
- Wheel built: `rhan-2.1.0-py3-none-any.whl`; `check_wheel_clean.py` returned OK; stage1b fixtures present.
- Fresh-venv (system-site): `rhan doctor --self-check` passed (exit 0); `run_conformance()` returned True.
- `tests/unit/test_manifest.py` - all passed after regeneration.
- Identity hash (default `RunConfig`): `11b15c29bc4016d4` (unchanged).

## Not exercised
- GitHub Actions not run (cannot run here); CI config provided.
- `llama-cpp-python` extra not installed/tested (by design).

## Pre-existing failures (not caused by this WP)
- `tests/integration/test_cli.py` - collection error on Python 3.10 (tomllib missing); runs on 3.11.
- `tests/integration/test_notebooks.py`, `test_notebooks_kernel.py` - collection error (nbformat missing).
- Same export/preflight/scripts-listing/spawn failures as WP01.

## Open questions
None.