# Phase A — Measurement Semantics (2026-12-06)

## Commands
```
PYTHONPATH=. .venv/bin/python scratch/diag_phase_a.py
PYTHONPATH=. .venv/bin/python scratch/diag_metric_mismatch.py
```

## Findings
- Exact FILTERING posterior at epoch 0 = exact_posterior(obs=[obs0]) (single epoch).
- Exact SMOOTHED posterior at epoch 0 = exact_posterior(obs=[obs0,obs1]).detection_marginals[0] (joint).
- Reference path (BeliefFilter) epoch-0 particles are FILTERING. Comparing to smoothed exact gives median KL 0.0922 (p95 0.9311) for T=2 epoch 0; comparing to filtering exact gives median 0.0037 (p95 0.0512). 183/200 cases improve; ~25x reduction.
- P3-SYS epoch-0 marginals are SMOOTHED (joint 2-epoch). vs smoothed exact: median 0.0159 (p95 0.0606) over 50 small cases; vs filtering exact: median 0.1275. P3-SYS is self-consistent with smoothed.
- BeliefFilter retained ancestry/lag smoothing (lag_epochs, smooth_lag) does NOT make the reported particle marginals smoothed; snapshot.particles remain filtering; snapshot.smoothed exists but harness uses particles. MH uses current-epoch target only (use_full_lag=False).

## Conclusion
The reference path's T=2 "failure" is primarily a METRIC MISMATCH (filtering particles vs smoothed exact), not a sampling failure. Filtering-vs-filtering median 0.0037 passes. P3-SYS is smoothed and matches smoothed. Owner must decide certification target (OPEN_DECISIONS D1).