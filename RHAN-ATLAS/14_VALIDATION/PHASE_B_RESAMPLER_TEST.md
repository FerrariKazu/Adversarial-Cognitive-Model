# Phase B — Resampler Test (2026-12-06)

## Command
```
PYTHONPATH=. .venv/bin/python scratch/diag_bias_per_seed.py
PYTHONPATH=. .venv/bin/python -m pytest tests/test_p3_sys_resampling.py -q
```

## Output (diag)
```
seed 0 : [15, 10, 17, 8]  N*p=[15.0, 10.0, 17.5, 7.5]
...
option 2 (p=0.35, N*p=17.5) per-seed count distinct values: [17, 18]
mean frequency over 2000 seeds: max abs diff 4e-05
```

## Fix
tests/test_p3_sys_resampling.py::test_systematic_bias_over_seeds now asserts per-seed counts are floor/ceil of N*p (2000 seeds), aggregate bias <0.001, and that non-integer N*p options vary across seeds. Bias 0.0 for integer N*p options is structural (systematic guarantee), not coincidence.

## Frozen G4 contract on incomplete cases (quote)
Harness collects complete cases only until target: "1000 T=1 + 1000 T=2 complete cases (1078/1000 T=1 attempts)"; run_case returns None when not complete; completeness reported separately as done/attempts. P3-SYS fails closed on incomplete epochs (returns INCOMPLETE, no particles).