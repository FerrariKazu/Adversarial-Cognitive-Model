# HANDBACK WP04

Commits: WP04 packaging commit + manifest regeneration commit.

## Files added/changed
- pyproject.toml: metadata, extras per LICENSING_DESIGN.md section 5, py.typed, console scripts, package data, entry points.
- rhan/cli_main.py, rhan/__main__.py: new entry point dispatching to orchestration.cli plus doctor/version/licenses.
- rhan/plugins.py: plugin registry (entry-point groups, list_plugins, load_plugin).
- rhan/diagnostics/__init__.py, doctor.py: doctor with core + plugin checks, JSON, self-check.
- scripts/check_wheel_clean.py: wheel/sdist cleanliness check.
- .github/workflows/ci.yml, release-build.yml.
- docs/GETTING_STARTED.md.

## Public API
- rhan.plugins.list_plugins(group), load_plugin(group, name), register_builtin
- rhan.diagnostics.doctor.run_doctor(self_check=False) -> dict
- rhan doctor CLI command

## Tests
- Existing unit + invariants green. Manifest up to date.

## Not exercised
- GitHub Actions not run (cannot run here); CI config provided.
- Real wheel install in CI not run locally beyond build check.

## Licences
- No new dependencies added beyond extras declared.
