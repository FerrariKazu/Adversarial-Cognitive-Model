# WP06 design - Looped world model, play-data sampler, latent-planning baseline (D-160..169)

Status: DESIGN-FIRST. Awaiting "design approved" before implementation.

## Goal

Three independent parts, each its own commit series:

A. `LoopedPredictor`: a weight-tied recurrent predictor (one block applied T times) with an output head at every loop iteration (multi-exit), identical call signature to the existing `WorldModel` so the planner and S5/S6 can swap it in. Exit selection by a pluggable `ExitPolicy`. Training loss = weighted sum over exits.

B. `PlayDataSampler` / `make_play_windows`: builds (state, action, next-state) training tuples from unlabeled play sequences without class labels. Leakage tests prove labels are never read and TRAIN-only sequences are used.

C. `LatentPlanningPolicy`: CEM / random-shooting MPC in latent space choosing the next view by predicted information gain over a horizon H; same `Policy` interface as `greedy_ig`.

Nothing here claims looping/multi-exit improves anything. No real-data runs. No edits to S5/S6/S7 code (only new files + an INTEGRATION file). Default run identity hash unchanged.

## Part A - LoopedPredictor

### New file `rhan/world_model/looped.py`

- `ExitPolicy` (Protocol): `select(exits: Sequence[Mapping[str, Any]]) -> int` (0-based exit index). Deterministic.
- `FixedDepthExit(depth: int)`: requires `depth >= 1` (no default). `select` returns `min(depth - 1, len(exits) - 1)`.
- `UncertaintyExit(threshold: float)`: requires `threshold` (no default; this is the gate number). `select` returns the first index whose exit uncertainty `<= threshold`, else the last exit.
- `LoopedPredictorConfig(PredictorConfig)` with new fields:
  - `n_loops: int = 3`
  - `weight_scheme: str = "uniform"` (`uniform` | `linear`)
  - `exit_policy: str = "fixed"` (`fixed` | `uncertainty`)
  - `exit_depth: int = 1`
  - `exit_threshold: Optional[float] = None` (required when `exit_policy == "uncertainty"`)
  - validation rejects unknown schemes/policies and missing thresholds.
- `LoopedPredictor(nn.Module)` (duck-typed to `WorldModel`; same `cfg`, `forward`, `mean_std`, `predict_np`):
  - `__init__(self, cfg, exit_policy=None)`. If `exit_policy is None`, build from `cfg` (fixed or uncertainty with its required threshold). `exit_policy` is a required argument conceptually; `None` is only a convenience that reads the config.
  - One shared block (`_LoopBlock`: a single `TransformerEncoderLayer` or GRU layer + mix, exactly as `WorldModel` uses) and one shared head (`mu`, `lv`, `vis`, `z`). The block and head are created once; `n_loops` only controls how many times the block is applied. Parameter count is therefore independent of `n_loops`.
  - `forward(b)`:
    1. Normaliser check identical to `WorldModel`.
    2. Tokenise history and query exactly as `WorldModel`.
    3. For `t in range(n_loops)`: apply the shared block to the (query + history) sequence with the same padding mask; read the query position; apply the shared head; record an exit dict `{"r_mu", "logvar", "vis_logit", "z", "uncertainty"}` where `uncertainty = float(mean(exp(0.5 * logvar)))`.
    4. `exit_index = self.exit_policy.select(exits)`.
    5. Return `{"r_mu", "logvar", "vis_logit", "z", "exit_index", "exits", "z"}` using the selected exit's tensors. Extra keys are additive; all existing keys keep their shapes.
  - `mean_std` and `predict_np` identical to `WorldModel` (use the selected exit's outputs).
  - `state_dict`/`load_state_dict` work unchanged; `exit_policy` is reconstructed from `cfg` on load (it carries no parameters).

### Loss

New function `looped_world_loss(model, b, vis_weight=0.1, weight_scheme=None)` in `looped.py`:
- Calls `model(b)` once, reads `exits`.
- Per exit: NLL and vis BCE exactly as `world_loss`, using that exit's `r_mu`/`logvar`/`vis_logit` and the same normaliser/target residual.
- `keep_z = 0.0 * exit["z"].sum()` per exit so DDP reduces all outputs (no unused parameters).
- Weights: `uniform` -> all `1/T`; `linear` -> `1..T` normalised to sum 1. `weight_scheme` defaults to `model.cfg.weight_scheme`.
- Returns `(total_loss, {"nll_exit_{i}": ..., "mse_exit_{i}": ..., "vis_exit_{i}": ..., "exit_index": ...})`.

### Training

New `train_looped_predictor(w_tr, w_val, cfg, train_cfg, run_dir, vis_weight=0.1, session=None, store=None)` in `rhan/world_model/training.py` (or `looped.py`), mirroring `train_world_model`, constructing `LoopedPredictor(cfg)` and using `looped_world_loss`. Returns `(LoopedPredictor, TrainResult)`.

### Config integration

`LoopedPredictorConfig` subclasses `PredictorConfig`, so `to_dict`/`from_dict`/manifest machinery work. `LoopedPredictor` is exported from `rhan.world_model` only after implementation.

## Part B - Play-data sampler

### New file `rhan/world_model/play_data.py`

- `PlayDataSampler` dataclass/config-free class:
  - `__init__(self, history=4, max_ahead=2, min_history=1, drop_prob=0.0, stride=1, dt_scale=10.0, seed=0)`.
  - `sample(features, poses, visibility, seq_ids, frame_ids, rows, *, actions=None, role=SplitRole.TRAIN) -> Windows`:
    - Raises `LeakageError` if `role != SplitRole.TRAIN`.
    - Calls `make_windows(...)` with the provided rows only. Never accepts or reads a `labels` argument.
    - Returns `Windows` (acts as (state, action, next-state) tuples: history = state, `act` = action, `tx` = next state).
- Module function `make_play_windows(...)` with the same signature as `make_windows` plus `role=SplitRole.TRAIN`, delegating to `PlayDataSampler`. This keeps the "no labels" contract visible at the call site.
- `PlayWindows = Windows` alias for clarity.

Leakage contract: the sampler has no `labels` parameter at all, so a tripwire object cannot be read. TRAIN-only is enforced by the `role` argument and by the caller passing TRAIN rows; the sampler raises on any other role.

## Part C - Latent-planning baseline

### New file `rhan/world_model/latent_planner.py`

- `LatentPlanningPolicy(Policy)` (name `"latent_planner"`), same `act(view) -> Action` interface as `GreedyIGPolicy`.
- Constructor:
  - `__init__(self, predictor, obs, dependence, cfg, n_samples, seed, horizon=3, n_shoot=64, cost_exponent=1.0)` where `predictor` is any object with `predict_np`/`predict` (a `WorldModel`, `LoopedPredictor`, or `ModelSet`).
  - `horizon` must be `>= 1`.
- Algorithm (random shooting in latent space, honest, not tuned to win):
  1. For each affordable candidate, build a query window from the acquired history (as `WorldModelAnnotator.query_windows`).
  2. Predict the forecast feature mean/visibility with `predictor`.
  3. For each of `n_shoot` random sequences of up to `horizon` distinct affordable candidates:
     - Roll out in latent space: at each step, append the predicted mean feature/pose/visibility to a surrogate history, re-query the predictor for the next candidate, and score the predicted information gain of that step using `GainEstimator.expected_entropy` on a belief updated with the predicted logits (`score_fn(predicted_mean)`).
     - Accumulate predicted gain; stop the sequence if the budget would be exceeded.
     - Score = total predicted gain / (cost_sum ** cost_exponent).
  4. Select the first candidate of the best-scoring sequence; tie-break by lowest candidate index.
  - Common random numbers seeded per `(episode_key, step)` via `derive_seed`.
  - Budget: only sequences whose cumulative cost fits `view.remaining_cost` are scored; the chosen first candidate is always affordable (`view.candidates` already contains only affordable candidates).
  - Deterministic under seed.

The policy never reads labels or hidden features; it uses only `PolicyView` and the predictor. It is a baseline for comparison, not a claim of improvement.

## S12 stage

### New files

- `rhan/orchestration/cfg_looped_wm.py`: `LoopedWMConfig(BaseConfig)` with fields:
  - `feature_from: str = "S2"` (`S0` | `S2`)
  - `history: int = 3`, `max_ahead: int = 2`
  - `n_loops: int = 3`, `d_model: int = 48`, `d_latent: int = 12`
  - `weight_scheme: str = "uniform"`
  - `exit_policy: str = "fixed"`, `exit_depth: int = 1`, `exit_threshold: Optional[float] = None`
  - `n_members: int = 1`, `vis_weight: float = 1.0`, `n_boot: int = 300`
  - `train_drop_prob: float = 0.2`, `eval_drop_prob: float = 0.4`
  - `nominal_level: float = 0.95`
  - `train: Dict[str, Any] = field(default_factory=dict)`
  - validation mirrors `WorldConfig` plus the looped-specific rules.
- `rhan/orchestration/stage_looped_wm.py`: `run_s12(ctx) -> StageOutcome`.
  - Inputs from S0/S1/S2/S5/S6 (features, poses, windows). Reuses `world_inputs`, `pose_array`, `leakage_report`, `make_windows` exactly as S5.
  - Trains one `LoopedPredictor` (and optionally the GRU baseline) on S5's TRAIN windows, evaluates on DEV-B.
  - Reports per-exit prediction error and cost:
    - metrics: `n_loops`, `param_count`, `exit_policy`, `weight_scheme`, and for each exit `exit_{i}_nll`, `exit_{i}_mse`, `exit_{i}_vis`, plus `selected_exit_distribution` and `skill_vs_persistence_nll` for the selected exit.
  - Invariants: `no_future_leakage`, `weight_tying_param_count_independent_of_T` (checked by instantiating with T=1 and T=n_loops and comparing parameter counts), `gradient_flows_to_all_exits` (checked on one TRAIN batch).
  - No gate thresholds; numbers only.

### Integration (Claude wires these; not edited here)

- Add `S12` to `EXT_STAGE_CONFIGS` in `rhan/orchestration/configs.py` importing `LoopedWMConfig` from `rhan.orchestration.cfg_looped_wm`, mirroring the `S10`/`OpenSetConfig` pattern.
- Register `S12 -> run_s12` in `rhan/orchestration/registry.py`.
- Add `LoopedPredictor`, `LoopedPredictorConfig`, `looped_world_loss`, `train_looped_predictor`, `FixedDepthExit`, `UncertaintyExit`, `ExitPolicy` to `rhan/world_model/__init__.py`.
- Add `PlayDataSampler`, `make_play_windows`, `PlayWindows`, `LatentPlanningPolicy` exports.
- Add `cfg_looped_wm` and `stage_looped_wm` to the manifest's package list (already covered by `rhan/orchestration`).

## Tests (write first, after approval)

Under `tests/synthetic/test_w6_looped.py` (or split):

1. Shape/contract: `LoopedPredictor` forward returns the same keys as `WorldModel` plus `exits`/`exit_index`; output shapes match; `predict_np` returns 4 arrays.
2. Weight tying: parameter count identical for `n_loops=1` and `n_loops=5` (same cfg otherwise).
3. Each exit produces a valid output: `len(exits) == n_loops`, each has finite `r_mu`/`logvar`/`vis_logit`/`z`, and `std > 0`.
4. Exit policy determinism: same inputs -> same `exit_index`; `FixedDepthExit` and `UncertaintyExit` (with an explicit threshold) behave as specified.
5. Gradient flows to all exits: a backward pass yields non-zero gradients for every exit's contribution (check via per-exit loss backward or gradient of total loss w.r.t. shared block non-zero and all exit heads' parameters receive gradient).
6. Play sampler never touches labels: patch a labels array with a tripwire object raising on `__getitem__`; sampler runs without triggering it; sampler has no `labels` parameter.
7. TRAIN-only: `PlayDataSampler.sample(..., role=SplitRole.DEV)` raises `LeakageError`.
8. Planner: `LatentPlanningPolicy` chooses only affordable candidates, never exceeds budget, deterministic under seed (same episode key -> identical action sequence).
9. S12 runner on the synthetic fixture produces a manifest/`StageOutcome` with the promised metric names (`exit_0_nll`, etc.).
10. Default run identity hash unchanged (`11b15c29bc4016d4`).

## Compute / memory (RTX 4060, 8 GB)

- `n_loops=3`, `d_model=48`, `d_latent=12`: the block is applied 3 times per forward; memory ~3x a single pass but still well under 1 GB for smoke batch sizes. Real runs use the same defaults overridden by YAML.
- `LatentPlanningPolicy` with `n_shoot=64`, `horizon=3` multiplies predictor calls by 64*3 per decision; acceptable for the S7 episode counts on CPU smoke scale. Real runs may lower `n_shoot`.

## Risks

- Multi-exit heads sharing one head means all exits use the same read-out; this is the simplest weight-tying interpretation. If Claude wants per-exit heads, that changes parameter count with T and breaks the "independent of T" invariant; flagged as an open question.
- `UncertaintyExit` threshold is a gate number supplied by the caller; this design provides no default, per the master brief. The S12 config requires it when `exit_policy=uncertainty`.
- Latent rollout uses predicted means as surrogate observations; it is a baseline, not a claim. It can exploit prediction errors if the predictor is wrong; the trust-gate machinery from W5 is not applied here (documented).
- GRU looped variant is less natural than the transformer variant; if it proves awkward, ship transformer-only and document the GRU as unsupported for the looped model.

## Open questions for Claude

1. Should `LoopedPredictor` subclass `WorldModel` for `isinstance` compatibility, or stay a sibling with duck typing? Subclassing with an overridden `__init__` (not calling super) gives isinstance compatibility but is slightly unusual. Recommendation: subclass, to keep `ModelSet`/training code paths working with minimal changes.
2. Should the S12 stage reuse `ModelSet` or store `LoopedPredictor` directly? Recommendation: store directly via `torch.save`, since `ModelSet.load` hard-codes `WorldModel`.
3. Latent planner horizon and shooting count defaults: 3 and 64 are operating defaults, not thresholds. Confirm acceptable.
