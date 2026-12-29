# IMPLEMENTATION DECISIONS (reversible engineering decisions; escalations are in BLOCKERS.md)

D-001 Self-contained package `rhan`; does not import `stage0a`/`noesis_vision`/RHAN-Bi-v1. Conventions are kept compatible with Stage 0A
      (timm `vit_base_patch14_dinov2.lvd142m`, ImageNet mean/std, 224 px, SHA-256 sidecars, atomic writes, HF batching/retry).
D-002 Evidence is a *score*, never silently a likelihood ratio. The integrator pools centred log-scores with a single fitted gain `beta`
      (default 1.0, flagged UNFITTED). Output reliability is UNVALIDATED unless a certificate registry says otherwise.
D-003 Set-mode integration = GLS pooling under a correlated-noise model: E = 1'Σ⁻¹S, n_eff = 1'Σ⁻¹1. Exact duplicates (equal dedup_key) are merged
      before integration; records are processed in content-derived canonical order, giving bitwise permutation invariance.
      Rationale: Bi-v1 stored order-dependent per-record weights (audit Report 2 N-series); here belief is a pure function of the ledger.
D-004 Dependence coefficients are DOCUMENTED PRIORS (status HEURISTIC_UNFITTED) until `fit_dependence` runs on a named dev partition; bootstrap intervals
      accompany fitted ρ; `bound="upper"` option for conservative integration.
D-005 Ledger = hash chain + optional per-entry HMAC + external anchor (count, head). Docs/tests state what each level can and cannot detect.
D-006 Provenance enum OBSERVED/INFERRED/PREDICTED/SIMULATED enforced at ledger append (only OBSERVED, or SIMULATED in a separate ledger) and
      in the integrator; LatentState.as_evidence_record always raises.
D-007 Training unit = optimizer step; checkpoints only at step boundaries; data order = f(seed, epoch, batch idx) so resume is bit-exact (tested).
D-008 T4 specifics: fp16 autocast + GradScaler (no bf16), per-device 16 GB budget, single-GPU independent processes preferred for feature extraction,
      DDP optional and *benchmarked* (rhan.training.benchmark) rather than assumed.
D-009 Checkpoints are loaded with weights_only=False (they carry RNG/sampler state) only after SHA-256 sidecar verification; documented.

## D-010 Slot Attention: what the fixture showed (2026-11-23)
- Without soft position embeddings in the *encoder input* and decoder, slots could not localise objects and the decoder
  memorised (val reconstruction rose while train fell). Fixed by adding Locatello-style soft grid embeddings to both.
- With them, unsupervised feature-reconstruction slots reach matched IoU 0.48-0.63 (4 seeds, 1200 CPU steps) vs 0.157 for a random
  partition on `make_tracking_scenes(n_prototypes=6)`. Seed sensitivity is large; tests therefore use multiple seeds.
- The optional supervised-mask loss (Hungarian-matched BCE from step 0, weight 1.0) was worse (mean 0.455). Default stays 0.
  A curriculum (unsupervised first) was NOT tried. No claim is made about real images.
- Fixture lesson recorded: objects whose appearance is an independent random vector per scene make reconstruction a memorisation
  problem; the fixture now offers shared prototypes (`n_prototypes`).

## D-011 W4 world model: findings from the simulated fixtures (2026-11-25)
- Learned passive model (transformer, 500 steps CPU) beats persistence on held-out sequences (paired sequence-cluster CI of the MSE
  difference excludes 0) and temporal averaging, but a ridge regression on the pose change (`RidgePose`) is in the same neighbourhood
  (learned within 15% of ridge in the test; on the probe run ridge was slightly better). The fixture's view dependence is linear, so
  this is expected; NO claim that the neural predictor is needed on real images. Baselines stay mandatory comparators in every W4 table.
- Predicted spread does not rank per-window error (Spearman ~0): the query's quality/visibility is not an input to the variance head.
  `ResidualScale` (CALIB-only) restores near-nominal marginal coverage (|cov-0.95|<0.04 in the test) — marginal, not conditional, validity.
- W4-Action: the model demonstrably uses the action (shuffled-action MSE > 1.05x). The first audit version used a LINEAR state->action
  predictor and PASSED a confounded dataset (policy a = f(sin 2az, cos 3az)). Fixed: held-out 5-fold ridge on a fixed nonlinear basis
  (quadratic + random Fourier features); confounded R2 0.73 vs random ~0. The audit remains a necessary-condition check only:
  unobserved confounders cannot be detected from logged data. Real action-labelled data: none (B-006).
- Model-based expected entropy reduction (`rollout.mc_expected_entropy_reduction`) rewards forecasts that CONFIRM the current belief
  (confirm +0.43 > flat -0.06 > contradict -0.39 in the probe) and a confident-but-arbitrary forecast scores high. It is therefore not an
  information gain and MUST NOT be the sole W5 objective. W5 design consequence: use a class-conditional observation model fitted on TRAIN
  data (expected entropy under y ~ current belief) and let the world model supply only low-dimensional, auditable quantities (predicted
  visibility/quality, pose novelty); compare against random/fixed/max-uncertainty baselines under equal budgets.
- A flat (zero-score) hypothetical record slightly raises entropy because GLS pooling dilutes the pooled score (D-003): intended behaviour.

## D-012 W5 active perception: design and findings on the simulated fixtures (2026-11-25)
- Interface: a policy receives ONLY a `PolicyView` (integrated belief, acquired history, per-candidate metadata: pose, camera, cost,
  novelty, optional world-model signals computed from the acquired history). Never the label, the environment, or the features/visibility of
  an unacquired view. Tested by mutating every hidden view and the label and asserting identical view hashes and identical actions.
- Equal conditions: same object/seed, free identical initial view, same candidate set and costs, same budget, same head, same integrator;
  enforced by a condition hash checked before any comparison number is produced. Budget is checked before any state change (`BudgetExceeded`).
- Expected-information rule: NOT the model-based forecast EIG of W4 (it rewards confirmation, D-011). Instead expected posterior entropy
  under y ~ current belief and a view score drawn from a TRAIN-fitted class-conditional observation model (optionally conditioned on the
  candidate's visibility), pooled through the same W3 integrator (dependence-aware: a re-look from the same pose adds less than a distant view;
  tested). The world model may supply ONE low-dimensional signal (predicted visibility); it cannot move the scores. A fast vectorised path is
  tested to equal `what_if_belief` to 1e-10.
- "Prediction errors are not exploitable": (1) `TrustGate` prior fitted on CALIB from MAE skill AND within-candidate-group rank correlation
  (a model with good average error but wrong ordering gets 0), (2) online evidence can only LOWER trust, never raise it above the prior,
  (3) zero trust reduces the world-model planner exactly to the model-free planner (tested action-for-action). Foil: `ForecastConfidencePolicy`
  (head confidence on the forecast mean) is led to bad views by confidently-wrong forecasts (tested); the ungated planner is led likewise; the
  online guard recovers part of the loss.
- Simulator fixes found while building W5: the first frame of every episode was easier (AR(1) noise started at 0) — now stationary; occlusion
  strength is parameterised (`vis_floor`, `vis_gain`; defaults unchanged for W4).
- Findings (simulated, equal budget 8.0, ~5 extra views): oracle-visibility upper bound NLL 0.83-0.85 vs random 1.05 (acc 0.73-0.75 vs 0.63);
  trained W4 visibility predictor: ranking skill within a candidate set was ~0 with 240 training episodes, 0.26 (after 1 view) / 0.77 (after 2 views)
  with 720 episodes — MAE skill alone had hidden this (MAE already beat the marginal), which is why the prior uses rank correlation.
  Trained-W4 policy vs random, n=80: NLL -0.149 [-0.271,-0.015]; vs model-free greedy: -0.108 [-0.158,-0.061]; acquired visibility +0.040
  [-0.015,+0.099] (not significant at n=80; the n=100 probe gave +0.07). Accuracy differences were within noise in every configuration.
  Pooled beliefs are under-confident with the default accept thresholds (accept rate 5-13%): thresholds must be derived on DEV (Gate G-stage), not assumed.
- Limits: single known object per episode; offline replay is valid for STATIC objects only and can choose only recorded views; the simulator is
  designed so that viewpoint matters — no claim about real images.

## D-013 W6 reasoning controller: authority boundary (2026-11-25)
- Typed input = immutable summaries (belief top-k, evidence counts, candidate costs/novelty/gain-per-cost, budget, offered experiments/hypotheses);
  no tensors, no labels, no ledger handle. Free text is bounded and control-character-stripped; '<' and '>' are escaped inside the JSON so no data string can close the DATA block.
- Output = `Proposal` (provenance INFERRED, fixed): observe(id) | stop | run_experiment(id) | none. It cannot be turned into evidence (raises), is logged only in an `EventLog`
  (a hash-chained ledger constructed with `allowed=()`, so it refuses every evidence record), and has NO authority over the belief or the final accept/abstain decision (computed by the W3
  terminal rule from the belief). Parser: one JSON object, whitelisted keys only (a model that tries to emit `belief`, `label` or `assert_class` fails parsing).
- Validator checks SAFETY (offered, affordable, not a premature stop); it does not judge QUALITY. A valid-but-poor model passes it (tested). Adoption of a model-driven controller therefore requires the
  preregistered paired non-inferiority gate against the deterministic controller (`noninferiority_gate`; margins are mandatory arguments - none are invented here).
- Deterministic controller = mandatory fallback; property-tested to be validator-valid on 600 random inputs; reproduces the W5 greedy-IG policy action-for-action. Any model failure (parse, invalid, timeout, exception,
  abstention) degrades to it; 3 consecutive failures open a circuit breaker for the episode; if even the fallback were invalid the guard fails closed (`none` -> stop acquiring).
- Finding: symmetric candidates (e.g. +1/-1 rad moves) tie EXACTLY in expected gain; a model that sees gains rounded to 6 decimals and the fallback (full precision) can differ only at such ties (tested).
- Not done / limits: the small open-model adapter (`HFCausalLMAdapter`, greedy decoding, pinned revision) is plumbing only: no weights, no network here (B-010); the vision-language path is an interface only
  (`images=` raises NotImplementedError). Only mock models were exercised. No claim about any LLM's usefulness.
- Invariants checked by AST scan: no proprietary model API import anywhere in `rhan` or in requirements; `rhan.core` is a leaf; only the W5 environment and `BeliefEngine` append evidence; nothing below the controller imports it.

## D-014 W7 Causal Experimental Engine: design, findings, limits (2026-11-26)
- Scope (deliberately narrow, no causal-discovery claim): a CLOSED, finite space of fully specified discrete SCMs (`rhan/causal/scm.py`; explicit CPTs, latent variables summed out, exact `do()` by graph surgery and enumeration). A hypothesis is supplied, never discovered. Every conclusion is a statement about the stated space and prior (`CLAIM_SCOPE` travels with each `CausalClaim`). Reliability of the conclusion thresholds is UNVALIDATED (`ConclusionRule.status = UNVALIDATED_DEFAULTS`: tau 0.95, data-only Bayes factor >= 10, goodness-of-fit alpha 0.01 are conventions, not derived values; a real gate must preregister them).
- Observational vs interventional is structural: `Experiment.regime` is DERIVED from `do` (cannot be declared). Observational data enter the same likelihood but cannot change posterior odds inside an observationally equivalent class (tested to 1e-12 with 6000 observational samples per truth; EIG of `observe` < 1e-12). `see()` (conditioning) is kept as a tested operation to make the see/do difference visible: for the 2-variable family P(Y=1|X=1)=0.85 under all three hypotheses, P(Y=1|do(X=1)) = 0.85 / 0.5 / 0.5.
- Planning: exact information gain I(H; counts) of the multinomial outcome by stars-and-bars enumeration (fixed-seed Monte-Carlo only above `max_enum`, method reported). Checked against closed forms (perfectly separable = ln 2; two-hypothesis KL formula), bounds (0 <= EIG <= H(prior)), monotonicity in n, and a Monte-Carlo estimate. Candidates ranked by EIG per cost; experiments with EIG < 1e-9 are reported uninformative and are never proposed (the engine says "nothing affordable can separate the plausible hypotheses" instead of spending budget).
- Bug found by my own verification and fixed (pinned by a regression test + a mutation test): hypotheses with a different topological order (Y->X) indexed outcome cells in a different order from the others, so their likelihood was computed against permuted counts. `SCM.observed` is now sorted by name so every SCM over the same observed variables shares one canonical cell order. Executors report `observed()` and the engine refuses a mismatch.
- Authority boundary (all tested): only OUTCOMES of an executor update the posterior (SIMULATED always; OBSERVED only if the log was built with `admit_observed=True` AND a logged human `Approval` is given per experiment); PREDICTED / INFERRED outcomes are refused by log and engine; the shipped real-world executor is an interface stub that raises `NotImplementedError` (nothing is ever intervened on); budget is checked before any state change; the engine re-checks any chooser's choice (offered, affordable, unaltered) so even a bypassed W6 validator cannot make it run something else; the only writers of the posterior state are `__init__`/`_apply` (AST test). The W6 bridge (`rhan/controller/cee_bridge.py`) offers only informative+affordable experiments, and the controller cannot decide "identified" (the engine's rule does).
- Conclusions: `identified` needs posterior >= tau AND a data-only log Bayes factor >= log 10 over EVERY competitor AND goodness-of-fit not rejected; `prior_dominated` (posterior >= tau but the data alone do not carry it: e.g. prior 0.97 and only observations), `unresolved` (reports the plausible set; e.g. the reverse chain vs the fork are not separable by do(X) and the engine says so), `out_of_space`. Out-of-space guard = max over hypotheses of exact Monte-Carlo p-values of the G statistic, valid for the composite null "some hypothesis in the space generated the data", CONDITIONAL on the realised experiment sequence (approximate under adaptive design; an exact version would replicate the planner).
- Findings (simulated, deterministic seeds; numbers are what the tests measure, nothing is tuned): (1) The hazard the guard exists for is real: with the latent-confounder truth outside a {X->Y, Y->X} space, the naive posterior reached >= 0.95 on a WRONG hypothesis in 19/20 runs; the guard flagged 20/20 (p at its resolution floor 1/401). (2) In-space false-rejection rate of the guard at 0.05 was 15/300 = 5.0% (nominal). (3) Posterior calibration under data-dependent stopping (truth drawn from the prior): observed vs expected wrong identifications 3 vs 4.7 (z=-0.8; 2 vars), 1 vs 1.8 (z=-0.6; 3 vars, prior 0.5/0.3/0.2), 1 vs 3.4 (z=-1.3; random strategy) - consistent; two injected bugs (cell-order, ignoring `do`) are detected by the harness. (4) Strategies under equal budget (12 cost units, 60 runs each, same executor seeds): 2 variables - EIG identifies 100% (mean cost 5.5, log-loss 0.021) vs random 75% (7.9, 0.168), fixed-order 82% (7.1, 0.064), observation-only 0% (log-loss = ln 3 exactly); paired differences in log-loss vs random -0.147 [-0.285,-0.052], vs fixed -0.043 [-0.077,-0.019]. 3 variables - EIG 100% identified / 98.3% correct (mean cost 3.8) vs random 88% correct (5.6), fixed 90% (6.6); vs random -0.030 [-0.065,-0.003]; vs fixed -0.067 [-0.345,+0.154] (NOT resolved at n=60). So: the planner's advantage over observation-only is certain, over random is modest, over a fixed cycle is unresolved in the 3-variable case; the advantage is largest where one experiment (do(Y)) separates all hypotheses.
- Limits: tiny discrete models enumerated exhaustively (2^k cells); no continuous variables, no cycles/feedback, no learning of mechanisms, no structure search, no selection/measurement-error model; hypotheses with exactly equal predictions under every available experiment are provably unresolvable (`identifiability_report` lists them); the prior over hypotheses matters (a uniform prior over labelled hypotheses is not a uniform prior over equivalence classes); myopic (one-step) design, re-planned after each outcome; the audit log is tamper-EVIDENT (chain + replay) but a full consistent rewrite is only caught with an external anchor or HMAC (tested with the anchor).

## D-015 W3 pooling: long-only information weights, near-duplicate override (2026-11-29)
- The pooled evidence is `E = sum_k a_k s_k` with weights `a >= 0` (`rhan/evidence/integrator.py`, `pooling_weights(long_only=True)`): `a = Sigma^-1 1` when that is already non-negative, otherwise the exact non-negative least-squares solution of the same minimum-variance problem (NNLS on the Cholesky factor). `n_eff = sum a`.
- Why: the unconstrained BLUE uses the *assumed* noise correlations to cancel shared noise, which yields negative weights and `n_eff > K` for near-singular correlation structures (a 1~2~3 chain with rho = 0.7 gives n_eff = 10 for K = 3). That is an inference about noise structure the data never validated; the long-only rule can only discount, and with non-negative correlations `n_eff <= sum q_k <= K` (dependence can never create evidence). The unconstrained rule is kept as an explicit ablation (`clip_negative_weights=False`); S4 reports how often it would have counted more independent observations than were observed.
- `DependenceModel.is_near_duplicate`: same frame index, same camera (or camera missing) and near-identical features are treated as copies (`rho = rho_max`) regardless of the fitted coefficients, so a fitted model cannot "learn" that a re-submitted frame is independent. Thresholds are documented defaults (cos 0.995, view 0.99, time 0.99), reported in the limitations of every integration that used them.
- Not claimed: the dependence coefficients are `HEURISTIC_UNFITTED` unless S4 fitted them on a named DEV partition; neither status is a calibrated statement about real images.

## D-016 `n_eff_min` is an explicit configuration value (2026-11-30)
- An ACCEPT needs `n_eff >= n_eff_min`. The value (`EvidenceConfig.n_eff_min`, default 1.5) is a documented design default, **not derived**: S4 derives `tau_accept` / margin on DEV-fit snapshots *given* it, records the value in the stage notes, and refuses to derive thresholds (documented defaults used, noted) when too few unblocked DEV-fit snapshots exist. `n_eff_min < 0` is a `ConfigError`. Changing it changes the run identity.

## D-017 W5 environment: feature covariate only with a fitted dependence; planners are blind to candidate feature similarity (2026-11-30)
- The active-perception environment integrates acquired evidence with the same `DependenceModel` S4 fitted. The feature-similarity covariate needs the mean-centring vector only a FITTED model carries (with the unfitted prior, the raw cosine between two views of one class is dominated by the shared class component), so with an unfitted model `cos_feat` stays "missing".
- The planners' what-if integration (`GainEstimator`) cannot use that covariate for a *candidate* (its features are hidden before acquisition). Consequence, documented rather than hidden: a planner does not see feature redundancy that the realised belief does account for. This is a limitation, not a leak (no hidden information reaches the planner).

## D-018 Controller input is quantised to the precision of its serialisation (2026-12-01)
- `rhan/controller/build.py` rounds every number to 6 decimals (`_q`), the precision `ControllerInput.to_dict` serialises. The typed input and the text a model reads then carry identical information (a fixed point of `to_dict`), and a choice cannot flip on numerical noise below that precision (e.g. Monte-Carlo gains of symmetric candidates; see the exact ties noted in D-013).

## D-019 The facade's default planner is the model-free greedy information-gain ranker (2026-12-02)
- `RHANSystem.from_run(planner="greedy_ig")` is the default; `"world_model"` (visibility forecast shrunk by the CALIB trust prior; needs S5 and S7) is opt-in. Reason: no gate result supports the world-model ranker (smoke evidence shows no significant advantage; G6/G7 have no final-test verdict). The default controller is the deterministic one (`note == "no-primary"`, `fallback_used True`): no model-driven controller ships (B-010).

## D-020 The evidence engine's verdict governs the controller's stop (2026-12-02)
- `Session.plan` / `drive` pass the BeliefEngine's own verdict (ACCEPT / ABSTAIN for the current belief) to `build_controller_input(decision=...)`. The single-shot W5 rule (`terminal_decision`) knows nothing about contradictions or revision hysteresis, so using it could let a controller stop while the engine still asks for evidence. The controller can propose, never decide; the final accept/abstain is the engine's.

## D-021 G9 reads the out-of-space metric at the in-space experiment budget; the guard's power there is low (2026-12-03)
- The out-of-space detection rate that G9 sees is measured at the **same budget as the in-space identification runs** (so the rate is about the protocol that would be used), and a data-rich protocol is reported next to it as a separate quantity.
- Smoke measurement (SIMULATED, 16 runs, a collider truth against chain-class hypotheses): flagged `out_of_space` 0.188 [0.066, 0.430] at the in-space budget (1.000 [0.806, 1.000] with the data-rich protocol) and **falsely identified in 0.750 [0.505, 0.898]**. So at a small budget the guard is weak and the engine often names a wrong in-space hypothesis. This is reported, not tuned away; it is the reason `ConclusionRule` stays `UNVALIDATED_DEFAULTS` and why no real-system claim is made (B-011). `examples/controlled_experiment.py` says so and shows the data-rich protocol.

## D-022 G10's headline compares at equal number of views (2026-12-03)
- The planner stops when the engine accepts; conventional arms that spend the whole cap would confound *when to stop* with *what to look at* and *how to pool*. The headline contrast (gate G10) is therefore `planned − conv_matched_pipeline`: conventional acquisition re-run for exactly the number of views the planner took in that sequence, plus the conventional pooling rule. It decomposes into acquisition (`planned − conv_matched_w3`) and pooling (`conv_matched_w3 − conv_matched_pipeline`) effects; the equal-cap cost view (`planned − conv_full_pipeline`) is reported beside it with views and spend per arm. All arms replay the same sequence, free initial view and offered views (`ReplayWorld`, condition hash).
- `stage1b_conformance` is deliberately not evaluated (B-001/B-009): G10 stays BLOCKED in this build.

## D-023 Top-level `kaggle/` holds runnable wrappers only; the implementation is `rhan/kaggle/` (2026-12-03)
- A top-level importable package named `kaggle` would shadow the real `kaggle` client library on `sys.path` when scripts run from the repository root. `kaggle/` therefore contains scripts only (no `__init__.py`); the code lives in `rhan/kaggle/`.

## D-024 GPU-path defects found by reading, the single-controller multi-GPU launcher (2026-12-01, extended 2026-12-05)
- Defects that CPU tests cannot see, fixed: (a) trained models stayed on `cuda:N` while every consumer feeds CPU arrays — `StageTrainer.fit` returns the plain module on the CPU; (b) validation closures held CPU tensors against a GPU model — `gpu.to_model_device`.
- `rhan/training/spawn.py`: the runner stays ONE process (it alone decides skip/resume/record and writes manifests); work that can use both T4s runs in worker processes started by the function that needs it: `ddp: spawn` (`@ddp_spawnable` trainers; rank 0's result returns) and shard-parallel extraction (`data.num_gpus`). A session stop reaches the workers through a stop file; a failing worker raises `SpawnError` in the controller; the resume identity includes the world size (resuming on a different number of processes is refused).
- 2026-12-05, found by running the three heavy trainers on 2 gloo workers: (1) `world_loss` read `model.norm` through the DDP wrapper (attribute hidden) → it now calls the model through the wrapper and reads attributes from `getattr(model, "module", model)`; (2) `WorldModel.z` (the `d_latent` read-out `predict_np` returns) has no training target, so under DDP its parameters never receive a gradient and the reducer fails. It now enters `world_loss` as `0.0 * z.sum()` (loss value unchanged, an explicit zero gradient, no `find_unused_parameters` graph traversal; DDP requires every forward output that depends on parameters to take part in the loss). **`z` is therefore untrained — it is not a learned latent**, no shipped consumer reads it, and LIMITATIONS says so. (3) `train_object_encoder` makes two forward passes (one per view) per step through the wrapper — verified to synchronise correctly. Under DDP its in-batch negatives are per device (no all-gather), so the effective contrastive batch is the per-device batch, not the global one.
- Tested: 2 gloo CPU workers only (mechanism, quality floor against the single-process run, pause/resume weight equality). **Not tested: NCCL, fp16 AMP and per-GPU memory on real T4s (B-002).** `rhan preflight --expect-gpus 2` runs an NCCL all-reduce smoke test on the target machine.

## D-025 Hardening decisions taken while testing the orchestration layer (2026-12-01 … 2026-12-05)
Each of these came from a test that exposed a silent failure mode; none changes a scientific criterion.
- Run identity: the config's *resolved* identity (defaults filled in, includes merged) is hashed after recursively stripping RUNTIME_FIELDS (paths, workers, devices, session limits, logging cadence), so moving a run between machines or sessions does not change its identity, while any scientific field does. Evidence digests are recorded in every stage manifest; the system fingerprint is the digests of the stages it was built from.
- Gates: only a final-test report that carries a `LookToken` from the `PartitionVault` counts as evidence; smoke and development reports are `counts_as_evidence=False` (mechanics only). The vault fails closed on a missing or inconsistent record, keeps an external anchor and stamps each look; a TEST-scope guard stops stages from reading the sealed partition. Spec freezing validates the spec (unknown gate/metric, non-finite thresholds, malformed file → `ConfigError`, not a traceback). The G9 calibration statistic is reported with a bootstrap interval, not a point value. A user-declared `--resolved B-0xx` is recorded in the report; an unknown id is an error (`open_blockers`).
- Export: the upload audit reads the *source* and records `source_audit`; symlinks and nested bundles are skipped; the raw-media rule is case-insensitive; `MANIFEST.sha256` has an external hash anchor so a consistent rewrite of the bundle is detectable; the archive is deterministic (fixed modes/ordering). The manifest vouches only for its own bundle.
- Configs: dataclass configs are type-checked on construction, the `train:` dictionaries are validated eagerly (`TRAIN_DICT_FIELDS`, unknown keys are errors), YAML 1.1 bare `off`/`on` are read as the strings they mean for `ddp`, and `read_config_file` is the single reader.
- CLI/runner: the first signal pauses at the next safe boundary and exits 75 (PAUSED); a second signal aborts (130); a session that ends between stages exits 75; BLOCKED and configuration errors exit 2; stage selection is validated before a run directory is created; with no `--config` and no run configuration the CLI says on stderr that it is using the built-in synthetic default (scope=smoke), so a mechanics-only run cannot be mistaken for a real configuration; placeholder paths (`REPLACE-WITH...`) fail preflight with a message naming what to add; a torn or mismatched feature store is a `DataAuditError` naming the store.
- Facade: `ViewSpec.pose_vector` must be exactly 7 finite numbers; `Session.observe` rejects non-finite visibility/quality/cost and malformed boxes *before* any state changes; `observe_image` without a perceiver is a `ConfigError`; `drive(mode=...)` accepts only `"plan"` or a `Policy` (a `None` used to plan silently — a real bug found by a test); `describe()` returns strict JSON.
- Examples fail with a one-paragraph message (not a traceback) when pointed at a missing or unfinished run.

## D-026 Notebooks are generated from one script, hold no outputs, and may run only stages that are not DONE (2026-12-05 … 2026-12-07)
- `scripts/make_notebooks.py` writes all twelve notebooks (`--check` fails if a committed notebook differs). Notebooks carry no outputs, so a diff shows only what changed and no result is ever stored in the file that produced it. Each notebook is a thin layer over `rhan.kaggle.notebook_support` and the same CLI commands, with the equivalent shell step printed beside it; there is no logic in a notebook that the command line lacks.
- A notebook runs a stage only if its manifest is not DONE with the same identity; a finished stage is skipped, not recomputed, and no notebook takes a sealed-test look (both are tested against a finished smoke run and a stage-manifest digest).
- Found by testing the second session: `restore_previous` matched a hand-over state by *run name* while states record the *run directory*, so it never matched a real state and a resumed session would have started over. It now matches on the run directory, and says why when another run's state is attached.
- Tested three ways: structure and every shown command (exact flag names, because argparse accepts abbreviations); an in-process executor over all twelve; and, where `nbclient` and a kernel are installed, a real Jupyter kernel started in `notebooks/` without `PYTHONPATH`. All twelve also ran in order in one real kernel from nothing (smoke profile, CPU). Not tested: Kaggle.

## D-027 The documentation is checked mechanically (2026-12-06)
- `tests/unit/test_docs.py` fails when a document shows a command whose subcommand or flag does not exist, links or names a file that does not exist, cites a blocker, decision or gate id that does not exist, or uses a validation word (validated, calibrated, "state of the art", "proven") without a negation before or after it. It cannot check that prose is *right*; it checks what can be checked, because commands, paths and ids are what rot first.
- Claims that came out of checking the code rather than memory and were corrected in the text: which stages the S3/S5 notebooks run, G0's "unevaluated" (not "not satisfied") invariant, that a safety margin at or above the session budget is an error rather than a silent pause, what happens without a weights hash, and the D-011 findings (spread ~0 Spearman, ridge comparable).

## D-028 The language-model smoke script is a harness; it does not settle B-010 (2026-12-07)
- `scripts/smoke_controller_llm.py` replays a few DEV sequences with a named model proposing through the same guarded path as the default system (strict JSON, validator, circuit breaker, deterministic fallback) and reports the fallback rate, the proposal sources and the model fingerprint. It requires a pinned `--revision`, validates the run *before* loading a model, writes nothing into the run, and its `--selftest` mode uses a scripted stand-in (tested; it says nothing about any real model).
- It deliberately computes no performance or non-inferiority number: whether a model-driven controller may be used is the pre-registered gate G8 against the deterministic controller. B-010 stays open until a real model has been run and that gate evaluated. No proprietary-model client is imported anywhere in it (tested).

## D-029 Lint and manifest policy (2026-12-07)
- Unused imports and variables were removed with `autoflake` (pyflakes findings: 89 in the package, scripts and Kaggle code and 36 in the tests, before; 4 deliberate ones after), excluding package `__init__.py` files and test helpers re-exported to other tests. The roughly 360 remaining pyflakes lines are `__init__.py` re-exports, which carry `# noqa: F401` (flake8 and ruff honour it; pyflakes alone does not). Afterwards every `from rhan… import name` in the repository was checked to resolve (2,276 names) and the whole suite was re-run. The few leftovers (an availability check importing `torch`, `transformers` in skip guards, a side-effect import in an example) are deliberate.
- `scripts/make_manifest.py` writes `IMPLEMENTATION_MANIFEST.md` (a measured inventory plus human-written readiness verdicts) and `MANIFEST.sha256`; `tests/unit/test_manifest.py` fails if either is stale, if the readiness table says anything is TRAINED or SCIENTIFICALLY VALIDATED, or if it cites a blocker, decision or gate that does not exist. Regenerate it as the last step of any edit.

## D-030 The model text path: chat template, reasoning blocks, visible rejections (2026-12-09)
- First Kaggle smoke with Granite 4.2 3B produced 0 usable proposals out of 10 (fallback rate 1.0) and the report could not say why. Two defects in this repository were found by reading the code: the adapter fed the prompt as a bare string (no chat template, which instruction-tuned models expect), and a rejected reply was discarded without recording what the model had written.
- Changes: `HFCausalLMAdapter` applies the tokenizer's chat template when it has one (`--no-chat-template` restores plain text); `strip_reasoning` removes `<think>...</think>` blocks and reports an unfinished one as "out of tokens while thinking" instead of parsing a half-thought; a parse failure now carries the first 160 characters of the output; the smoke report adds `why_fallback` (counts by reason) and `first_rejections`.
- The circuit breaker stops calling a model after consecutive failures, so "10 of 10 fallbacks" can contain few real model calls; `why_fallback` shows how many were `circuit-open`.
- What this does not establish: it is not known that these defects were the cause of the Granite result. Nothing here was run against a real model in this workspace (B-010 stays open). The scientific question (may a model drive the controller) is decided only by G8.

## D-031 The model's turn starts with a JSON prefix (2026-12-09)
- The second Kaggle smoke (Granite 4.2 3B, chat template applied) still gave 0 usable proposals out of 10, but now with visible output: every reply began with prose reasoning ("We need to produce a JSON object with fields ...") and the 160-token budget ended before any JSON. That is a model that reasons in plain text before answering, not a template failure.
- Change: with a chat template, the assistant turn is started with `{"kind": "` (`json_prefill`, on by default, `--no-json-prefill` to switch it off) and the prefix is returned together with the continuation, so the parser still reads one complete JSON object. A rejected reply now shows both its start and its end.
- Not established: that Granite then produces valid proposals (not run), and nothing about model quality. The prefix constrains the format, not the content; whether a model-driven controller is acceptable remains the job of G8. B-010 stays open.

## D-032 The S4 evidence gain is identified: bounded, plateau-resolving (2026-12-09)
- Two real runs of the same configuration reported opposite S9 headlines. Cause: `fit_gain` searched log g up to e^7 (~1100); on easy data the NLL is ~0 for every large gain, the optimum is not identified, and the optimiser landed anywhere on the plateau (146.6 in one run, 0.874 in the other). That corrupted the conventional baselines and the integrated-system comparison.
- Change: the search stops at g = 30 (`MAX_GAIN`) and, among all gains within 1e-3 NLL of the best, the smallest is returned. `fit_gain_info` reports `capped` and `flat`; S4's integration result now carries `gain_fit_diagnostics` and `gain_fit_flags`, so a run says when the gain was not identified by the data.
- Consequence: S4/S9 numbers from earlier real runs are not comparable with runs after this change; rerun before comparing. Not established: that the integrator beats the baselines (G4/G5/G10 decide that, on data with headroom).

## D-033 Selective risk: label-independent scan start, and conformal risk control (2026-12-09)
- Defect: `select_threshold_for_risk` started its fixed-sequence scan at 20 accepted rows. With 12 frames per sequence the design effect is ~12, so 20 rows are ~1.7 effective samples, the first Clopper-Pearson test could never pass, the scan stopped, and S3 returned "abstain on everything" whatever the accuracy.
- Change: `min_accepted=None` now starts at ceil(2 * n0 * m), n0 = ln(delta)/ln(1-target) (the effective size at which zero errors certify the target) and m = mean rows per cluster. It uses no labels. The factor 2 is a pre-set choice so a single early error does not end the scan with no power.
- Added `conformal_risk_threshold` (Conformal Risk Control, Angelopoulos et al. 2022) with the SEQUENCE as the exchangeable unit: loss per sequence = fraction of its frames accepted AND wrong; smallest threshold with n/(n+1) * mean loss + 1/(n+1) <= alpha. No design-effect approximation; the 1/(n+1) floor is reported and infeasibility is stated (with the sequence count that would be needed). It bounds the accepted-and-wrong rate; selective risk = that / coverage is reported next to it. Default alpha = target_risk * target_coverage (`ReliabilityConfig.crc_alpha` overrides).
- Tested by Monte-Carlo (expected risk on fresh sequences <= alpha). Not a guarantee under distribution shift, and not a validated certificate: DEVELOPMENT scope as before.

## D-034 Calibration under shift and a held-out-category test (2026-12-09)
- S3 now also fits a temperature on CALIB plus noise-shifted CALIB and reports raw / clean-fit / shift-aware calibration on clean and shifted DEV-B (`calibration_under_shift.json`). Diagnostic only: the clean-fit temperature remains the primary calibrator; the shift is the same SIMULATED additive noise as before.
- Real semantic shift: `data.ood_categories` (CO3D) holds categories out of the class space and every split. S0 extracts them with the same encoder into their own store (`ood_viewdata/`), audits that no image or sequence is shared with the in-distribution data, S2 pools their object features with the same mask head, and S3 reports (`novel_category_shift.json`): AUROC of novelty detection for four scores (shift score, 1 - max prob, ensemble epistemic, 1 - p_correct) against DEV-B, the shift detector's flag rate on both, and the fraction of novel rows each selective rule ACCEPTS (each one is a confident wrong answer). `ood_synthetic_classes` does the same for the smoke fixture (plumbing only).
- Scope: held-out categories of the same dataset, same capture protocol. It tests semantic novelty, not natural covariate shift or adversarial inputs.
- The Kaggle Cell 1 now fetches 30 training categories + 8 held-out ones (run name `rhan-kaggle-v2`; the old run directory's config no longer matches and must not be resumed).

## D-035 Novel-category report: per category and the full trade-off curve (2026-12-10)
- First real 30+8 run: the conformal threshold (alpha = 0.2 x 0.8 = 0.16 on the accepted-and-wrong rate) came out at 0.0142 and accepted 99.9% of in-distribution rows, because the model's own error rate (~5%) is already below alpha; it therefore accepted 83% of novel-category rows. That is correct behaviour for the quantity it controls (in-distribution risk) and useless for novelty. The target-coverage threshold accepted 10% of novel rows.
- S3 now also writes `per_category` (AUROC and acceptance for each held-out category) and `tradeoff_curve` (in-distribution coverage / selective risk / novel acceptance per threshold) to `novel_category_shift.json`. Reporting only; no threshold was changed. Choosing an operating point that accounts for novelty is an open decision (needs a calibration split of the novel categories and a stated novelty prior; not done).

## D-036 Headroom benchmark, novelty-aware operating point, multi-level shift calibration (2026-12-11)
- Finding from the real 30+8 run: single-view accuracy was ~95%, so the integration, planning and object-head gates (G2/G4/G7/G10) had no headroom to show a gain; their nulls say "nothing to improve", not "the method does not work".
- Degraded views: `rhan/encoders/degrade.py` (occlusion, blur, low resolution; deterministic per image hash; masks and labels stay those of the original image). Config `data.degrade_*`; the degradation identity is part of the feature-store name, so clean and degraded features never mix.
- `scripts/headroom_probe.py` (+ `rhan/orchestration/headroom.py`): a multinomial probe on sequence-disjoint halves measures single-view vs fused (4 views) accuracy over a ladder clean/mild/medium/strong. Pre-registered rule: the first level with single-view accuracy <= 0.80 and fusion gain >= 0.05; if none qualifies, "strong" is used and the result says the rule was NOT met.
- S3 `novel_category_shift.json` now has `operating_point`: a mixture conformal-risk threshold (stated novelty prior, `novelty_alpha`) is calibrated on half of the held-out categories and judged on the other half, next to the in-distribution-only conformal rule and the target-coverage rule. Guarantee needs novel calibration sequences exchangeable with future novel ones, which is NOT given for a new category; reported as an empirical check only.
- `calibration_under_shift.json` fits temperature at noise levels [0.5s, s] and evaluates at [0, 0.5s, s, 1.5s, 2s] (arms: clean_fit / shift_aware_single_level / shift_aware_multi_level / raw_softmax); levels outside the fit range show whether the calibration extrapolates.
- Not established: that any of this helps on real degraded data; no real run has been made with it.

## D-037 G8 at scale with pre-registered margins (2026-12-11)
- `rhan/orchestration/g8_scale.py` + `scripts/g8_at_scale.py` run the S8 controller comparison for several small models on the same episodes of a finished run. Margins are frozen in `configs/prereg/g8_margins_v1.json` (nll 0.03, accuracy 0.03, at least 100 episodes, fallback rate at most 0.25, negative control must be flagged). Verdicts: NONINFERIOR, NOT_SHOWN, UNDERPOWERED. A run that departs from the margins is labelled EXPLORATORY.
- S8 now passes device/dtype/local-files-only to the local model, and its claims text states whether the controller was a stand-in or a real model.
- Not established: no real-model result exists. B-010 stays open until one does.

## D-038 Gate-threshold pre-registration and freezing (2026-12-11)
- `configs/prereg/gate_thresholds_v1.json` holds PROPOSED thresholds for G2-G10 (G1 needs the Stage 0A reference). They come from what each criterion would have to mean, not from any measured value, and are meant for the degraded benchmark, which has not been run. The implementer proposes; the project owner must approve or change them BEFORE use.
- `scripts/freeze_thresholds.py` (`rhan/orchestration/prereg.py`) copies the cleaned file into `<run>/prereg/frozen_specs.json` with a sha256 record `FROZEN.json`; refuses a different file for the same run, and refuses freezing after any of S1-S9 has started unless `--allow-after-start` (the record then says `pre_registered: false`). `validate --specs <run>/prereg/frozen_specs.json` then grades the gates against exactly those numbers.
- Limit: a hash stored next to the data detects accident, not deliberate replacement; record the sha256 somewhere outside the run directory. Sealed test partition: unchanged, opened only through `evaluate --partition test --confirm-single-look` for G10.

## D-039 V1.2: a degraded S0 read its feature store under the clean name (2026-12-11)
- First real run of V1.1 (`rhan-kaggle-v3-medium`, degradation level medium) crashed in S0 with FileNotFoundError for `.../store/features/STORE.json`. Cause: extraction wrote the store as `features_deg-<id>` (D-036) but `_extract_route` read it back as `features`. The smoke fixture has degradation off, so no test exercised the combination; the same combination in the held-out-category path was consistent.
- Fix: the read uses `_store_name(cfg)`. New test `test_s0_runs_with_degradation_active_and_keeps_clean_and_degraded_stores_apart` (fails on V1.1 code, passes on V1.2). A run directory that failed in S0 with the same configuration can be resumed: the extracted shards are reused.
- `scripts/g8_at_scale.py` now exits with code 1 when any model ends with an ERROR verdict (V1.1 exited 0 after printing two errors, which looked like success).
- Lesson recorded: a new configuration axis is not tested until one run with the axis ON has passed through every stage; the full-pipeline check on a degraded generated-PNG route is in `tests/integration/test_pipeline_stages.py` for S0 only, and S1-S9 on degraded features were checked once by hand (see PROGRESS.md), not by a standing test.

## D-040 V1.3: G8 redesigned (spend criterion, positive control, power analysis) (2026-12-12)
- Why: on the v3-medium run (100 episodes, margins 0.03/0.03) neither small model could have passed. The accuracy difference has a 90% interval about +-4 points at n=100, so even an identical controller cannot show "no worse than -3 points"; and the negative control was "flagged" only because its NLL interval was wide (its accuracy was 2 points better). Both LLM controllers also spent about 5.3 cost units against 2.4/2.0 for the deterministic controller: accuracy and NLL alone hid that they never stop early.
- `noninferiority_gate` has an optional spend criterion (hi of the paired spend difference < `margin_spend`) and returns every criterion's estimate, conservative bound, limit and met flag. `gate_power(...)` simulates the joint power of the same rule for an assumed true gap (0 = truly equal, or a fraction of the margin) and reports episodes needed for 80% power per criterion.
- S8 adds a POSITIVE control (`near_equivalent_rule`: the deterministic rule but 10% of observe choices take the second-best affordable candidate, deterministic by hash). A gate that cannot pass a near-equivalent controller cannot say anything about a real model. S8 also writes `power` (truly equal; one third of the margin) and `positive_control` into `controller_comparison.json`.
- `configs/prereg/g8_margins_v2.json`: margins NLL 0.05, accuracy 0.05, spend 0.6; at least 250 episodes; joint power at equal gap >= 0.8; positive control must pass; negative control must be flagged; verdicts NONINFERIOR / NOT_SHOWN / UNDERPOWERED. Disclosed in the file: the margins and the spend limit were chosen after seeing the v3 run, never after any v4 data; nuisance SDs come from v3. `g8_at_scale.py` gains `--all-episodes` and `--prereg`; its summary lists each criterion with estimate, bound and limit, and says whether the prereg file was frozen inside the run (`prereg_frozen_in_this_run`).
- `configs/prereg/gate_thresholds_v2.json` = v1 with the G8 NLL excess 0.05 (consistent with the margin file); approved by the project owner 2026-12-12.
- Not established: that any real controller passes. With ~290 episodes the NLL criterion may still be UNDERPOWERED (needs roughly 190-470 depending on the true gap); the verdict then says so instead of NOT_SHOWN.

## D-041 V1.3: replication run design (2026-12-12)
- Cell 1 v4: `SEED = 29` (applied as `seed=29`), 120 sequences per category (was 60), 60 per held-out category, disk check before the download, `FREEZE_THRESHOLDS = True`: gate_thresholds_v2 and g8_margins_v2 are frozen into the run directory right after the workspace exists and before any stage (idempotent for the same files; a different file is refused). Run name `rhan-kaggle-v4-medium-s29`.
- Honest limits: the first 60 sequences per category are the same as in v3 (hash order) and splits are recomputed, so this is a replication on a larger overlapping pool, not an independent sample. The thresholds were approved after the v3 numbers were seen; what is pre-registered is that no threshold is changed after the v4 data exist. The sealed TEST partition is still unopened.

## D-042 V1.4: G8 prints a progress line (2026-12-14)
- Why: with a real language model S8 evaluates about 1,200 controller decisions per model and wrote nothing to the screen while it did (`JsonlLogger(echo=False)`), so a long Kaggle cell looked identical to a hung one and its log froze mid progress bar of the weight loading.
- S8 now prints one line per 10 episodes (model label, episode count, seconds elapsed, path of the audit file). The audit file `<run>/evaluation/g8_<tag>/<model>/_work/controller_audit.jsonl` gains one line per decision, so `wc -l` on it shows progress from a Kaggle Console. No number, gate or output file changes.


## D-050 V2: controller prompt contract, thinking switch, behaviour report (2026-12-14)
- Why: the first real small-model G8 audit (Granite 4.2 3B, 305 episodes) showed 1,237 "observe" proposals and no "stop" except one truncation fallback; the v1 prompt never says when to stop, the reply limit of 160 tokens truncated one answer, and the audit did not record the belief decision, so ignored ACCEPTs could not be counted.
- `SYSTEM_V2` states the decision contract (ACCEPT -> stop; otherwise observe the affordable candidate with the best gain per cost). `SYSTEM` (v1) is byte-frozen by a hash test. `prompt_version`, `max_new_tokens` and `enable_thinking` are config fields that are omitted from the run identity when at their defaults, so the identity hash of existing runs is unchanged (verified: 11b15c29bc4016d4).
- Each controller audit note now carries the state it was shown (decision, n_eff, step, remaining budget, candidate count, top class); `scripts/controller_audit_report.py` and `controller_comparison.json["behaviour"]` report stop-proposal rate, ignored-ACCEPT rate, fallback rate, truncations, views per episode.
- Not established: that prompt v2 makes any model pass G8. The spend criterion failed on v1 and more episodes cannot fix it; v2 is the experiment (Kaggle Cell 4 v4).

## D-060 V2: open-set rejection of unseen parts (stage S10, gate G11) (2026-12-16)
- Why: in the v4 development run about 75% of images of held-out categories were still ACCEPTED by the V1 rule (a closed-set head has no notion of "none of the above").
- `rhan/reliability/openset.py`: Mahalanobis, cosine k-NN (to a TRAIN reference), max-logit and energy scorers, each on a normalised scale (x - median)/(q95 - median) of known CALIB rows (a percentile scale saturates at 1.0 and flags nothing; found and fixed). Feature scorers get a threshold by leave-class-out: pseudo-novel classes are held out inside TRAIN/CALIB, the threshold is the alpha-quantile of their combined score, median across folds. Logit scorers cannot use pseudo-novelty (the head already saw those classes) and use a known-CALIB false-alarm quantile instead.
- `Session.decide()` turns ACCEPT/RETAIN/REVISE into ABSTAIN (`unfamiliar_part`) when enough views are flagged; belief, evidence and ledger are untouched, the controller can still stop, and an unfamiliar verdict can never become evidence. With no detector attached behaviour is bit-identical (tested).
- Stage S10 is an EXTENSION stage: it is not part of `run_all`, `STAGE_ORDER` is unchanged. Extension stage configs enter the run identity only when configured.
- Limits: tested on synthetic Gaussians and on the smoke fixture only; on the smoke fixture the leave-class-out threshold was costly (known coverage fell from 0.78 to 0.36), so the cost/benefit on CO3D is unknown until S10 runs. Novelty means held-out categories of the same dataset, not a defect or a part from another domain. G11 thresholds are proposed and unapproved.
- `freeze_addendum` pre-registers extension-gate thresholds into an existing run until S10 starts (the original freeze is not touched; refused after S10 ran or when a different file was frozen before).

## D-061 V2: replay recording, geometry backends and the static 3D viewer (2026-12-16)
- A replay (`rhan-replay/1`) is a recording of one finished Session: per-view belief, decision, spend, camera geometry, candidate views offered, the ledger with the exact preimage of every hash. The recorder refuses a session whose preimages do not reproduce their hashes. The page (vendored three.js r149, MIT, classic script so it works by double-click) recomputes every SHA-256 in the browser and has a tamper button that breaks the chain visibly.
- Geometry is decoration with a printed provenance (OBSERVED_GEOMETRY, RECONSTRUCTED, SYNTHETIC_PLACEHOLDER). It never enters the ledger or a belief. Surfaces are coloured by how many acquired views have actually covered them (frustum test), not by an invented confidence.
- Backends: none, synthetic placeholder, point-cloud arrays, PLY (ascii/binary LE), COLMAP text model (what LoopMap exports). Running LoopMap itself is NOT implemented here: its weights are gated and its Python API cannot be exercised offline; the supported hand-off is its COLMAP export.
- Tested headless (Chromium): load from file://, SHA-256 known-answer, chain verify, tamper detected, restore. Not tested: a real GPU, a real LoopMap export, an RTX 4060 frame rate.

## D-063 V2.2 research-preview candidate: licence, venue, G12 draft harness (2026-12-23)
- Apache-2.0 was specified in the owner's brief for this candidate as the licence of RHAN's own source code
  (explicit patent grant; compatible with reuse). This record was written by the coding agent, not by the
  owner: the   owner must confirm the choice, and check that the research group, the university and
  collaborators agree, before the candidate is made public. **This confirmation is still outstanding**
  (see D-066); the licence is not legally confirmed. Datasets and model weights are not bundled and keep
  their own terms; the upload policy keeps every unreviewed dataset withheld for derived artifacts.
- Venue: at the time of this record the candidate was not published; a clean repository was later pushed
  publicly to GitHub (see D-066). Zenodo downloads and DOI archiving are for a later tagged release. No PyPI
  publication and no upload were done in this step. The public release must come from a clean new
  repository built only from the files listed in `MANIFEST.sha256` (see D-064), not from this working
  repository.
- G12 is added as a DRAFT gate template with null thresholds (no number ships) and a fixture-only harness
  (`rhan/compositional/`, `scripts/g12_harness.py`). Its adapters for Super-CLEVR and MOVi-C read local
  normalized exports only; CLEVRTex is reserved. The terms of all three datasets are unread, so all three
  are recorded as unreviewed in `UploadPolicy`. The harness reports scope `smoke` and `counts_as_evidence=False`.
- G7 and G11 ship in the 2.x preview as documented limitations (see `docs/G7_LIMITATION_REPORT.md` and
  `docs/G11_LIMITATION_REPORT.md`); no threshold or development episode was retuned.

## D-062 V2: plain-language explanation layer (2026-12-16)
- `rhan/explain`: deterministic templates over the replay (no language model); each sentence is a recorded number. A language model for conversation can sit on top later; it adds no knowledge to RHAN.

## D-300 V2.2: G8 enforced-stop arm (exploratory) (2026-12-18)
- Why: prompt v1 (Granite) and prompt v2 (SmolLM3-3B, Granite) never propose a stop (0 stops, ignored-ACCEPT rate 100% for SmolLM3 v2 over 562 ACCEPT states): the models copy the highest gain-per-cost field. The preregistered G8 spend criterion therefore cannot be met by these controllers, whatever their view choices.
- What: `ControllerConfig.stop_rule = "model" | "enforced"` (default `model`, omitted from the run identity when default, so existing runs and the default identity hash are unchanged). `enforced` wraps the primary in `EnforcedStopController`: when the belief rule says ACCEPT a stop is proposed without calling the model; otherwise the model is asked as usual. The terminal accept/abstain decision is unchanged. The audit records `prompt_version = "<v>+enforced-stop"`.
- Status: EXPLORATORY. It was added after the development results of the free-stop arm were seen; `run_g8` marks any run with an enforced arm `exploratory=True`. A pass supports a claim about view selection only, never about stopping judgement, and must not replace the free-stop verdict.
- Not changed: margins, thresholds, prereg files, the verdict rules.

## D-301 V2.2: S8/G8 per-episode checkpoint and resume (2026-12-18)
- Why: a Colab session ended after 5 h and the language-model G8 run restarted from episode 0.
- What: after each episode `run_s8` writes the results of every policy, the controller decisions/inputs and the audit-log length to `_work/episode_cache/` (`rhan/orchestration/episode_cache.py`). A restart reloads the longest valid prefix of episodes, truncates the hash-chained audit log to the length recorded with the last reloaded episode, and continues. `compare_policies` gained two optional hooks (`preloaded`, `on_episode`); with both unset its behaviour is unchanged.
- Safety: the cache is bound to config hash, model label and fingerprint, seed, the episode keys and the digests of S0-S7; any difference discards it. A corrupt or short file ends the valid prefix. The audit chain is re-verified by the existing harness check. Numbers come from the same EpisodeResult objects, so for a deterministic model a resumed and an uninterrupted run agree (tested). Pickles are read only from the run's own `_work/` directory.
- Not changed: results, thresholds, margins, run identity. `_work/` is synced with the run directory (it is not in the stage digest), so a restarted notebook on another account resumes from the synced copy.

## D-302 V2.2: extension stages S12 (looped world model) and S13 (encoder bench) wired (2026-12-19)
- Why: WP06 and WP08 delivered `run_s12` and `run_s13` with their configs but left registration to the owner of the orchestration files.
- What: `LoopedWMConfig` and `EncoderBenchConfig` are registered in `EXT_STAGE_CONFIGS`; `S12` (requires S0 and S2, or S0 when `feature_from=S0`) and `S13` (requires S0) are registered in `STAGES` with no gates. Both are extension stages: they are not part of `run_all`, they feed no gate, and they are run with `--stages S12` / `--stages S13`.
- Scope: S12 reports per-exit prediction numbers only; S13 is report-only and never changes the default encoder. S13 needs real image items, so on the synthetic smoke fixture it is BLOCKED with a message saying so (tested). Neither stage supplies evidence for any gate.
- Not changed: default run identity hash `11b15c29bc4016d4`; core stages; thresholds. Test: `tests/integration/test_stage_s12_s13.py`.

## D-064 V2.2: handback corrections and clean public release (2026-12-23)
- Handback omission: the first handback did not list two edits to protected files. `rhan/evaluation/gates.py`
  adds only the G12 draft template (null thresholds, no sealed evaluator, criterion and invariants listed in
  `docs/G12_SPEC.md`); the reviewer accepted it. `rhan/refinement/batch.py` removes the wall-clock `created`
  field from the batch identity and content hashes so that the same batch spec gives the same id at any
  time. Batch ids planned before this change will differ; no existing batch file or result was changed.
- Public release: do not push the working repository (it also holds unpublished experiments and audit
  material outside the manifest). Build a clean new repository from the files listed in `MANIFEST.sha256`
  only, verify `sha256sum -c MANIFEST.sha256` in it, commit, and push that repository after the owner
  confirms the licence with the research group, the university and collaborators. No push was done in
  this step; a later step pushed the clean repository to `FerrariKazu/rhan-complete` (commit `88b18eb`,
  tag `v2.2.0`) and that incomplete publication is corrected in D-066.

## D-065 V2.3: split-builder fixes, G1 approval, dataset licences, confirmatory spec (2026-12-24)
- G12 split builder rewritten by the reviewer (gate-critical): sealed partition reserved by hash up front and
  never evaluated, size-matched easy/hard with recorded `unused` ids, relation-level held-out compositions
  (`dev-comp-rel`), group (sequence) integrity with group-level bootstrap clusters. Tests in
  `tests/unit/test_g12_compositional.py`. No threshold was added anywhere.
- G1: the owner approved the proposal in `docs/G1_THRESHOLD_SPEC.md` in principle (2026-12-23) and is open to a
  slightly more flexible value later. It is not frozen in `default_gate_specs()` until a freeze record exists.
- Dataset licences for Super-CLEVR (CC BY 4.0), MOVi-C (CC BY 4.0 data, Apache-2.0 code) and CLEVRTex (CC BY 4.0
  data, BSD-3-Clause code) are recorded as OWNER-REPORTED. They were not confirmed from the dataset pages the
  reviewer could read (two state no licence; one could not be fetched). `reviewed` stays False and derived
  uploads stay withheld until the licence text is checked at the source. Attribution is required.
- Confirmatory sizing for G2, G4 and G9: `docs/CONFIRMATORY_RUN_SPEC.md`.

## D-066 V2.2 publication correction and content audit (2026-12-24)
- Actual publication state: a clean repository built from the 480-file manifest was pushed publicly to
  GitHub as `FerrariKazu/rhan-complete`, commit `88b18eb1026f1ae0772f31c1c99d254bf6c679d3`, annotated
  tag `v2.2.0`. No GitHub Release, PyPI package or Zenodo record was created. The push happened before
  owner/rights-holder licence confirmation and before a content audit, so it is an incomplete
  publication. Removing files in a later commit does not remove them from that Git history.
- Licence: Apache-2.0 stays the proposed licence for RHAN-authored source code. Owner and relevant
  rights-holder (research group, university, collaborators) confirmation remains outstanding (D-063);
  the licence is not described as legally confirmed.
- Content audit: all manifest files were classified path by path. Excluded by default: `scratchpad/`,
  `WP_BRIEF/`, `docs_atlas/`, `docs/dev/`, `PROGRESS.md`, `results5_report.md`,
  `0001_g8_enforced_stop_and_resume.patch`, `build_v2_2_tarball.py` and
  `tests/fixtures/controller_audit_granite_v1_sample.jsonl` (audit sample from a run on a dataset with
  unreviewed terms; the test now builds its own rows). `scripts/make_manifest.py` skips these paths so
  `MANIFEST.sha256` is the allowlist. A hard-coded local path default in
  `scripts/g7_latent_planner_arm.py` was removed; a test that read a leftover `/tmp` report now builds
  its own payload. 71 files are excluded and 2 added (`docs/CONFIRMATORY_RUN_SPEC.md`,
  `tests/unit/test_batch_identity.py`), giving 411 allowlisted files.
- Protected-file changes: `rhan/evaluation/gates.py` keeps only the accepted G12 draft template (null
  thresholds, no sealed evaluator). `rhan/refinement/batch.py` now records an explicit batch identity
  scheme: `batch-identity/2` excludes the wall-clock `created` field; `batch-identity/1` is the legacy
  scheme that included it. `verify_batch` checks stored batches against the declared scheme, or against
  both known schemes for untagged artifacts, and never rewrites or silently reinterprets a recorded
  batch id. Deterministic-identity and backwards-compatibility tests are in
  `tests/unit/test_batch_identity.py`.
- Correction step: the candidate was rebuilt locally from the allowlist with regenerated manifest,
  documentation, changelog, wheel and source distribution. No push, remote tag change, GitHub Release,
  PyPI, Zenodo or credential access was done in this step.
