# HANDBACK CI r4 - Python 3.10 CLI test collection fix

Commit: `4ba2ec8`.

## Files changed
- `tests/integration/test_cli.py`: only the import changed to
  `try: import tomllib / except ImportError: import tomli as tomllib`; nothing else in the file
  changed.
- `pyproject.toml`: `dev` extra adds `"tomli; python_version<'3.11'"`.

## Review change addressed
`tests/integration/test_cli.py` previously failed collection on Python 3.10 because of
`import tomllib` (3.11+ only). Collection verified on Python 3.10.12:
`python3 -m pytest --collect-only -q tests/integration/test_cli.py` -> 72 tests collected, exit 0.

## Tests run
- Collection command above passed.
- Full `tests/unit` (excluding two-GPU `test_spawn*`) and `tests/synthetic` run; see WP06/WP08/WP02
  handbacks for the shared results and the 3 pre-existing device-mismatch synthetic failures.
- `tests/integration/test_cli.py` full execution was not run here (collection fix only).

## Not exercised
- No full integration suite run; only collection of the edited file on Python 3.10.

## Licences
No new runtime dependency; `tomli` is a dev/test-only backport already present locally.
