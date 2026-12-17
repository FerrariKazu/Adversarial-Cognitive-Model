# RHAN_M5_PROTOCOL

## Mission
Final M-series milestone: integrate ledger, assessment, graph, scheduler, and recurrent MulMON into an auditable evidence-reasoning pipeline and test whether evidence reasoning adds measurable value.

## Primary candidate
GQN-Jaco (official MulMON). Outcome: BLOCKED_BY_DATA (dataset unavailable).

## Pipeline
Incoming Observations -> Evidence Ledger -> Evidence Assessment -> Evidence Relationship Graph -> Evidence Reasoning Layer -> Processing Scheduler -> Recurrent MulMON -> Updated Slot State -> State Assessment/Audit -> Query Predictions -> Performance Evaluation.

## Four independent dimensions
Quality, Novelty, Contribution, Computation (kept separate; no scalar collapse).

## Scheduler baselines
A Original MulMON, B Chronological, C Uniform, D Max viewpoint diversity, E Quality-only, F Multi-axis evidence scheduler, G Random (multiple seeds), H Oracle (offline diagnostic only).

## Budgets
1, 2, 3, 5 processed observations. Equal-compute comparison mandatory.

## Success criteria
1 Pipeline auditable. 2 Original baseline reproducible. 3 All observations retained. 4 Online/offline boundaries preserved. 5 Deterministic decisions. 6 Statistically supported advantage. 7 No leakage/extra compute. 8 No unacceptable degradation. 9 Resource overhead measured. 10 Claims tested.

## Decision
M5_BLOCKED_BY_DATA (dataset unavailable; infrastructure verified).
