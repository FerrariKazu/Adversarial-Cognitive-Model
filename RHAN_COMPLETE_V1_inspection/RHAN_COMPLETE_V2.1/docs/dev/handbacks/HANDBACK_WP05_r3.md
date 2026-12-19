# HANDBACK WP05 r3 - hardening review notes

Commits: `25d582c`, `a0afdb0` (fix misplaced `encoding` argument in `rhan/reliability/openset.py`; `tests/unit/test_openset.py` 6 passed).

## Files changed
- `tests/hardening/test_determinism.py`: kept `xfail(strict=False)` with the S2 ~1e-6 reason; added a bitwise stage-artifact digest test that pins `torch.set_num_threads(1)` to test the multi-threaded reduction candidate; marked both long determinism tests `slow`.
- `tests/hardening/test_cpu_only.py`: runs the smoke pipeline in a subprocess with `CUDA_VISIBLE_DEVICES=""` so it cannot poison other tests; marked `slow`.
- `tests/hardening/test_no_network.py`: marked `slow`.
- Encoding sweep across non-frozen `rhan/` modules (UTF-8 on text I/O); no frozen file was edited.

## Tests
Command: `python3 -m pytest tests/hardening -o addopts="" -p no:cacheprovider -m "not slow"`
Result: 14 passed, 4 deselected (the three slow pipeline tests plus one optional).
Long tests are marked `slow`; they were not re-run in this focused pass.

## Frozen-file encoding problems (NOT fixed; for Claude)
AST check of frozen files found text I/O calls without `encoding="utf-8"`:
- `rhan/orchestration/context.py`: lines 119, 157, 166, 247
- `rhan/evaluation/collectors.py`: lines 102, 114, 181
- `rhan/evaluation/gates.py`: line 249
- `rhan/evidence/dependence.py`: line 183
- `rhan/evidence/stage1b_compat.py`: line 72

## Not exercised / open
- S2 non-determinism is still an open defect: the determinism tests remain `xfail(strict=False)`; the bitwise test reports whether `torch.set_num_threads(1)` fixes it when run.
- Areas 2 (ledger/replay integrity), 3 (atomic writes/resume), 4 (config fuzz), 8 (resource failures) remain not covered.
- No new licence or dependency.

## Open questions
Owner decision on fixing S2 non-determinism and on the frozen-file list above.
