# WP05 - Hardening (D-150..159) - NOT design-first

Read first: `00_MASTER_BRIEF.md`; `tests/` layout; `rhan/core/errors.py`, `rhan/core/hashing.py`, `rhan/ledger/`, `rhan/controller/{adapter,validator,guarded}.py`, `rhan/replay/recorder.py`, `rhan/colab/`.

## Goal
Make failures loud, typed and safe. Prove it with tests. Fix only what a failing test shows is broken.

## Method
For each area below: write adversarial tests first -> run -> each FAILING test is a defect candidate -> fix the minimal code (existing non-frozen files allowed ONLY for a demonstrated bug; list each fix with its test in the
handback) -> re-run. Tests that already pass stay as regression tests.

## Areas
1. **Parsers**: `extract_json_object` / `parse_proposal` / replay JSON / ledger JSON / config JSON with random bytes, truncated input, giant nesting, duplicate keys, NaN/Infinity, wrong types, unicode tricks, 10 MB strings.
   Expectation: typed error or clean rejection, bounded time and memory, never an uncaught generic exception.
2. **Ledger and replay integrity**: flip one byte anywhere in a ledger/replay file -> verification fails and names the first bad record; truncated file; reordered records; duplicated index; mixed line endings (CRLF/LF).
3. **Atomic writes / resume**: kill-simulation by raising inside the write at random points -> no partial files visible, resume produces the same result as an uninterrupted run (use existing `tests/resume` patterns).
4. **Config fuzz**: random override dicts against every `BaseConfig` subclass: either valid or `ConfigError`; identity hash stable for equal configs and changes for any semantic field change; default identity hash still `11b15c29bc4016d4`.
5. **Secrets**: set `HF_TOKEN`, `KAGGLE_KEY`, `KAGGLE_API_TOKEN`, `NVIDIA_API_KEY` to a sentinel; run a CPU smoke session + the colab helpers + doctor; assert the sentinel appears in no stdout/stderr, no file under the run dir, no exception message.
6. **No network**: patch `socket.socket.connect` to raise; the core CPU pipeline must still complete (only adapters that need weights may fail, and only with `DependencyUnavailable`).
7. **Remote code**: grep-test that `trust_remote_code=True` appears nowhere except a registry opt-in with a pinned 40-char revision.
8. **Resource failures**: simulated CUDA OOM / disk full / permission denied in adapters -> typed errors with an actionable message; the run directory stays consistent.
9. **Windows**: `PureWindowsPath` tests for every path that is stored in JSON (forward slashes in artifacts), reserved names (CON, NUL), long paths, `encoding="utf-8"` on every `open`/`read_text`/`write_text` in `rhan/` (write an AST test that flags calls without an encoding).
10. **Determinism**: two identical CPU smoke runs give identical stage manifests and ledger heads (excluding wall-clock fields that are not hashed).
11. **CPU-only**: the whole smoke pipeline runs with `CUDA_VISIBLE_DEVICES=""`.

## Deliverable
New test files `tests/hardening/test_*.py` (new directory), small fixes, `docs/dev/handbacks/HANDBACK_WP05.md` with a table: area -> tests added -> defects found -> fixed? (commit).

## Out of scope
Performance tuning, refactors, new features, changing any gate/threshold.
