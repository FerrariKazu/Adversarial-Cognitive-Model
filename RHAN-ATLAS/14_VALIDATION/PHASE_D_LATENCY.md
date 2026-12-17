# Phase D — Latency (2026-12-06)

## Command
```
PYTHONPATH=. P3_SYS_PROFILE=1 .venv/bin/python /tmp/prof.py
PYTHONPATH=. .venv/bin/python -m pytest tests/test_p3_sys_integration.py::test_p3_sys_worst_case_performance -q
```

## Profile (worst case: 3 entities, 4 detections, cap 512, node 4096)
```
elapsed 35.69s; enum_s 29.20; state_ctor_s 5.21; ukf_s 0.83; n_epoch_calls 74; n_assignments 22496
```
Pre-count shortcut for incomplete cases: IMPLEMENTED in _eval_epoch (early return before UKF caches/state construction when enumeration incomplete). Incomplete 3x4 case now 0.10s (was building full state).

Vectorization/lazy state construction: NOT implemented. A lazy version (construct new_continuous only for sampled indices) could cut state_ctor_s but requires verifying byte-identical outputs on fixed seeds; not verified in this pass. Deferred (owner decision D2).

0.5 s assertion: NOT edited (pre-existing failure; 36.15s measured).

## Proposed latency budget (owner decision)
Offline/batch certification only; no real-time constraint. Production cap stays 256 (0.15s/case). Cap 512 reserved for offline. If online use needed, implement lazy construction first (verify byte-identical).