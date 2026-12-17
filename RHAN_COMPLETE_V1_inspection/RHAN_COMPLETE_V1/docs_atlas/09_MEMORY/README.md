# 09 — Memory

Memory subsystems in RHAN COMPLETE v2: belief state, ledger (episodic), world-state memory,
semantic memory for the encoder features, procedural memory for planners/controllers.

The evidence ledger is the primary memory: append-only, hash-chained, resumable. Belief state is
a pure function of the ledger. World model (W4) holds predictive state in feature space.

See `rhan/memory`, `rhan/ledger`, `rhan/world_model`, `rhan/belief`.
