# Phase C — Production Shape (2026-12-06)

## Command
```
PYTHONPATH=. .venv/bin/python scratch/diag_phase_c.py
```

## Findings
- P3-SYS with 512 particles on small T=2 cases (2 entities, 2 detections): 20/20 complete; median per-det KL epoch0 0.0003.
- Systematic resampling is applied over the ENUMERATED OPTION SPACE (joint assignment histories), not over parent x option. Each output particle is an independent assignment draw with uniform weight 1/N; parent identity/ancestry is not preserved (ancestry=(k,)). There is no per-parent resampling.
- Fearnhead-Clifford style combined resampler would: (1) resample jointly over parent particles and assignment options, preserving parent diversity; (2) combine parent weights with assignment likelihoods into a single weight; (3) reduce particle degeneracy by avoiding N identical copies of a single high-mass assignment's state. NOT implemented (per instruction).