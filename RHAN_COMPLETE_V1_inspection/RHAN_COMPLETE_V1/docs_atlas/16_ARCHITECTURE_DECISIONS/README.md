# 16 — Architecture Decisions

Decisions are recorded in IMPLEMENTATION_DECISIONS.md as D-xxx. Selected:

- D-019: default planner is model-free greedy information gain.
- D-020: evidence engine's verdict governs stop.
- D-024: failed worker raises SpawnError; session stop via stop file.
- D-025: run identity removes runtime-only fields.
- D-038: pre-register thresholds before S1.
- D-040: G8 judged with positive/negative control, spend, power.
- D-042: S8/G8 progress line every 10 episodes.
- D-060: G11 open-set rule (V2 extension).

Full list in IMPLEMENTATION_DECISIONS.md.
