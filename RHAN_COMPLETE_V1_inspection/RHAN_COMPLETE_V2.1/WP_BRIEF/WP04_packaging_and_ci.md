# WP04 - Packaging, entry points, plugin registry, doctor, CI (D-140..149) - NOT design-first

Read first: `00_MASTER_BRIEF.md`; `pyproject.toml`, `requirements/*.txt`, `docs/INSTALLATION.md`, `rhan/orchestration/cli.py` (read only), `rhan/colab/env.py`.
Licensing context: `LICENSING_DESIGN.md` section 5 (extras structure). Implement EXACTLY the extras it lists; if you think one is wrong, ask.

## Goal
`pip install` of a built wheel works on Linux/WSL2, Windows 11 and a clean Colab/Kaggle session; the library is extensible by third parties; `rhan doctor` tells a user exactly what is missing. Build artifacts only; DO NOT publish.

## Deliverables
1. `pyproject.toml`: metadata, `requires-python`, dependency groups = the extras in LICENSING_DESIGN.md section 5; `py.typed`; console scripts `rhan` (-> a NEW `rhan/cli_main.py` that dispatches to existing
   `rhan.orchestration.cli` subcommands and adds `doctor`, `version`, `licenses` placeholders) and `python -m rhan`. DO NOT set a licence field or classifier for the licence (the owner has not decided; leave a
   clearly marked TODO comment). Do not rename the import package.
2. Plugin registry `rhan/plugins.py`: entry-point groups `rhan.encoders`, `rhan.geometry`, `rhan.controllers`, `rhan.chat`, `rhan.datasets`, `rhan.checks`; `list_plugins(group)`, `load_plugin(group, name)`;
   a plugin that fails to import is reported, never swallowed, never fatal for the others. Built-in components register through the same mechanism.
3. `rhan doctor` (`rhan/diagnostics/{__init__,doctor}.py`): runs core checks (python, OS, torch/CUDA/VRAM, numpy, disk, writable cache, HF token PRESENCE as boolean, network reachability optional) plus every check registered
   in `rhan.checks` (a check is a callable returning a dict `{name, status: ok|warn|fail|skip, detail, fix}`; WP03 supplies `check_loopmap`). Output: table + `--json`; exit code 1 on any `fail`. `--self-check` runs a
   tiny synthetic end-to-end session on CPU (use the existing smoke generator) and must finish in under 60 s.
4. `.github/workflows/ci.yml`: matrix ubuntu-latest + windows-latest x Python 3.10/3.11/3.12; installs the wheel (not the source tree), runs `rhan doctor --self-check` and the CPU unit + integration subset
   (exclude GPU/spawn tests). Triggers: push to `rhan-exp` and pull_request only.
5. `.github/workflows/release-build.yml`: `workflow_dispatch` ONLY (never on tag/push): builds wheel + sdist with `python -m build`, runs `twine check`, writes `SHA256SUMS`, uploads as a workflow artifact. No upload to
   any index, no GitHub Release creation.
6. `docs/GETTING_STARTED.md`: install (Linux/WSL2, Windows 11, Colab/Kaggle), 10-line quickstart, `rhan doctor`, where weights come from, what is research-only. Honest status statement (development scope).
7. `scripts/check_wheel_clean.py`: fails if the built wheel/sdist contains weights, runs, caches, `*.npz`, `*.pt`, `*.safetensors`, `results*`, anything over 5 MB, or secrets patterns.

## Tests (write first)
entry-point discovery with a fake plugin distribution (tmp dir + importlib.metadata); failing plugin reported not fatal; doctor JSON schema; doctor exit codes with a monkeypatched failing check; wheel content test
(build in tmp, inspect zip: package data present incl. replay viewer assets, no forbidden files); `python -m rhan --help`; `rhan version`; Windows path handling in doctor output (`PureWindowsPath`).
Report CI results from the actual GitHub run in the handback (link the run); if you cannot run Actions, say so.

## Out of scope
PyPI/TestPyPI upload, GitHub Release creation, licence choice, renaming packages, docs site generation.
