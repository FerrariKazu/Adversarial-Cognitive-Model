# WP06 - Looped world model with multi-exit, play-data sampler, latent-planning baseline (D-160..169) - DESIGN-FIRST

Read first: `00_MASTER_BRIEF.md`; `rhan/world_model/{predictor,training,rollout,eig,state,action,baselines,data,uncertainty}.py`; `rhan/active_perception/`; stages S5/S6/S7 in `rhan/orchestration/`; D-040..D-045 in
`IMPLEMENTATION_DECISIONS.md`. Claude has not decided any metric thresholds: this package produces REPORTED numbers only.

## Goal (three independent parts; each its own commit series)
A. **LoopedPredictor** (`rhan/world_model/looped.py`): a weight-tied recurrent predictor (one block applied T times) with an output head at every loop iteration (multi-exit), identical call signature to the existing predictor so
   the planner and S5/S6 can swap it in. Exit selection by a pluggable `ExitPolicy` (fixed depth, or uncertainty-based; the numeric threshold is a constructor argument with NO default that acts as a gate). Training loss =
   weighted sum over exits (weights: uniform or linearly increasing; a config field). Report per-exit prediction error and cost.
B. **Play-data sampler** (`rhan/world_model/play_data.py`): builds (state, action, next-state) training tuples from unlabeled "play" sequences (random/exploratory view changes) WITHOUT using class labels. A leakage test must prove labels
   are never read and that TRAIN-only sequences are used (existing `SplitRole` machinery).
C. **Latent-planning baseline** (`rhan/world_model/latent_planner.py`): cross-entropy-method / random-shooting MPC in latent space choosing the next view by predicted information gain over a horizon H; same planner interface as
   `greedy_ig`, so S7 can compare "latent planner" vs "greedy_ig" vs "fixed sweep". Context: in the dev run the world-model planner ~= greedy_ig and the fixed sweep beats the planner (S7); this baseline must be honest, not tuned to win.

## DESIGN-FIRST checkpoint
Commit `docs/dev/designs/WP06_design.md` covering: exact interfaces; how multi-exit heads share the existing `state`/`action` encodings; loss definitions; which existing tests/fixtures you reuse; the S12 stage you propose
(`rhan/orchestration/stage_looped_wm.py`, config `cfg_looped_wm.py`, inputs from S0/S1/S2/S5/S6, outputs and manifest metrics with direction); compute/memory for the 4060; risks. STOP for "design approved".

## Tests (after approval; write first)
Shape/contract tests of LoopedPredictor vs the existing predictor on the synthetic fixture; weight tying (parameter count independent of T); each exit produces a valid output; exit policy determinism; gradient flows to all exits;
play sampler never touches labels (patch labels with a tripwire object that raises on access); planner chooses valid affordable candidates only, never exceeds budget, deterministic under seed; S12 runner on the synthetic fixture
produces a manifest with the promised metric names; default run identity hash unchanged.

## Out of scope
Any claim that looping/multi-exit improves anything; real-data training runs (Claude schedules those); editing S5/S6/S7 code (only new files + an INTEGRATION file).
