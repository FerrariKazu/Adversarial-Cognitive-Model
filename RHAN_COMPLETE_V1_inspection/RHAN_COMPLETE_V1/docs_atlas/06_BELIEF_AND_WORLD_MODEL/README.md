# 06 — Belief and World Model

## W4 Predictive world model
Compact decoder-free model in frozen-feature space: given last observations of an object and a query
camera pose, a Gaussian over the feature residual plus a visibility probability. Passive and
action-conditioned variants; ensembles; residual-scale calibration; mandatory non-neural baselines
on identical windows; amortised expected-information head; action-identifiability audit.

## Constraints
No pixel generation. Outputs are PREDICTED (or SIMULATED). LatentState.as_evidence_record always
raises. PREDICTED never enters the ledger.

## Gate
G6 (skill vs persistence/baseline, interval coverage). Blocked by B-006.
