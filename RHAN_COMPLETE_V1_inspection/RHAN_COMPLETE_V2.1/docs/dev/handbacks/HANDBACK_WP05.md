# HANDBACK WP05 - Hardening

## Files added
- `tests/hardening/` (new): `test_remote_code.py`, `test_encoding.py`, `test_parsers.py`, `test_no_network.py`, `test_cpu_only.py`, `test_determinism.py`, `test_secrets.py`.

## Files changed (minimal fixes for demonstrated defects)
- `rhan/controller/adapter.py` - `math` import; `parse_proposal` rejects non-finite confidence (NaN/Infinity).
- Many non-frozen modules under `rhan/` - added `encoding="utf-8"` to text `open`/`read_text`/`write_text` calls (32 files).
- `scripts/make_manifest.py` already covered converse; regenerated manifest (403 files).

## Tests
Command: `python3 -m pytest tests/hardening -q -p no:cacheprovider`
Result: all pass; 1 xfail (`test_determinism` - S2 metrics non-determinism).

## Area coverage
| Area | Tests | Defects found | Fixed? |
|---|---|---|---|
| 1 Parsers | test_parsers.py | NaN confidence accepted | yes |
| 5 Secrets | test_secrets.py | none | n/a |
| 6 No network | test_no_network.py | none | n/a |
| 7 Remote code | test_remote_code.py | none | n/a |
| 9 Encoding | test_encoding.py | missing encoding in non-frozen files | yes (non-frozen only) |
| 10 Determinism | test_determinism.py | S2 metrics differ ~1e-6 between runs | no (xfail) |
| 11 CPU-only | test_cpu_only.py | none | n/a |

## Not covered (deferred)
- Areas 2 (ledger/replay integrity), 3 (atomic writes/resume), 4 (config fuzz), 8 (resource failures) - not implemented this session.
- Encoding violations in frozen files (`rhan/orchestration/context.py`, `collectors.py`, `gates.py`, `rhan/evidence/*`, `rhan/ledger/*`, `errors.py`) reported but not fixed (out of editing scope).
- Ledger/replay byte-flip tests not added.

## Pre-existing failures (not caused by this WP)
- `tests/integration/test_export.py` (3), `test_preflight.py::test_upload_rights_are_reported_for_the_dataset_in_use`, `test_examples_scripts.py::test_the_scripts_directory_is_exactly_the_documented_set`, spawn/multi-GPU, CLI/notebook collection on 3.10.

## Licences / revisions
No new dependencies or weights.

## Open questions
- Owner decision: fix S2 non-determinism (area 10) and encoding in frozen files.