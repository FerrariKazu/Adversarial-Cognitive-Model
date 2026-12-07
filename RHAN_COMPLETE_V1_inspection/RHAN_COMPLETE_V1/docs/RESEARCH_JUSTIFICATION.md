# Research justification

Why the system is built the way it is, what each choice rests on, what was rejected, and what result would make us change it. Engineering decisions have ids (D-0xx) in
[`IMPLEMENTATION_DECISIONS.md`](../IMPLEMENTATION_DECISIONS.md). Nothing here is a result: the evidence column says what has actually been measured, and for most rows that is "on a synthetic fixture only".

Literature is cited by author and year from memory of the papers; this workspace had no access to re-check them, so verify a citation before reusing it. The citations support *why a method is
reasonable*, never that it works here.

## The organising question

Can a system that looks at an object from several viewpoints decide **how much it knows, whether to look again, and where to look**, while keeping what it *observed* strictly apart from what it
*predicted*, *inferred* or *simulated* — and can that claim be tested without the tester being able to tune the test until it passes? Three principles follow, and most design choices are
consequences of them.

1. **Provenance is structural.** Evidence is only what was observed. Predictions (W4), proposals (W6) and simulations (W7) are useful for choosing what to look at, and are never allowed to count as
   evidence for a belief: the ledger refuses them in code. This blocks the most common silent failure of "predictive" systems, which is feeding their own forecasts back as data.
2. **Compare before you commit.** Every learned component is reported next to a simple baseline on identical inputs (CLS vs mask-pooled vs ROI vs slots; persistence / temporal average / ridge / GRU vs the
   world model; random / fixed / max-uncertainty / greedy information gain vs a world-model planner; conventional pooling vs set-mode integration; the deterministic controller vs a model-driven one).
   A component that does not beat its baseline is reported as not beating it (several do on the fixtures, and the defaults reflect that: D-019).
3. **Decide before you look.** Thresholds are frozen with a declared origin before the sealed partition is opened, once per gate, and the freeze and the look are in a hash-chained record
   ([`SCIENTIFIC_GATES.md`](SCIENTIFIC_GATES.md)).

## Subsystem choices

### W0: a frozen DINOv2 encoder and a cache
- **Choice.** Frozen DINOv2 ViT-B/14 features (Oquab et al., 2023), computed once and cached with hashes; datasets split by sequence.
- **Why.** Frozen self-supervised features give a strong, fixed representation whose only trained parts are small heads, which is what a two-GPU, five-hour-session budget can train and what makes every later
  stage cheap to re-run and to compare. Freezing also removes "the encoder moved" as an explanation of a difference between runs. Splitting by sequence is required because views of one object are
  not independent: splitting by image would leak identity between train and test.
- **Rejected.** Fine-tuning the encoder (cost, and confounds every comparison); DINOv3 and V-JEPA 2.1 as defaults (licence decisions and dataset-overlap audits are still open, B-007/B-008).
- **Would change it.** A parity check against the Stage 0A extraction failing (G1), or object-level accuracy being bottlenecked by the frozen features in a way that fine-tuning demonstrably fixes.
- **Status.** Mechanics tested with a stand-in encoder. The real weights' hash has not been recorded (B-005).

### W1: object-centric representation from predicted masks
- **Choice.** A learned foreground mask head on frozen patch tokens, with mask-pooled, ROI and Slot Attention arms compared on identical features (Locatello et al., 2020; the DINOSAUR-style
  feature-reconstruction objective, Seitzer et al., 2023); a pose-aware object encoder with an identity code and a view code; Hungarian association for identity over time.
- **Why.** Object-level evidence is what the downstream belief is about, and global CLS features mix object and background. Predicted masks are used in production so that the system never depends on a
  mask annotation at test time; ground-truth masks appear only as an *oracle ablation* that measures what predicted masks cost (gate G2).
- **Findings so far.** On a synthetic tracking fixture, unsupervised feature-reconstruction slots reached a matched IoU of 0.48–0.63 against 0.157 for a random partition, with large seed sensitivity;
  adding a supervised mask loss from step 0 was worse (D-010). The comparison against mask pooling and the object-level accuracy arms (G2) has not been made on real images.
- **Would change it.** Slots or the object encoder beating mask pooling on real data in a frozen gate.

### W2: reliability as certified, scoped statements
- **Choice.** Post-hoc calibration (temperature and vector scaling; Guo et al., 2017), deep ensembles (Lakshminarayanan et al., 2017), an evidential Dirichlet head (Sensoy et al., 2018) as a compared
  alternative, a learned error predictor, a class-conditional Mahalanobis shift indicator (after Lee et al., 2018), and selective prediction (Geifman and El-Yaniv, 2017). Every result is a
  *certificate* with a scope and a criterion; only a passed certificate allows the word "calibrated".
- **Why.** Calibration claims silently fail under shift and when measured on the data used to fit; the certificate forces the claim to name its data and criterion, and to be measured on a disjoint
  split. Evidence is kept a *score*: converting a confidence into a likelihood ratio is a modelling assumption that needs its own validation, so the code never does it implicitly.
- **Status.** Development-scope certificates with documented-default criteria only; the stage's own records resolve to `UNVALIDATED`. Gate G3 additionally requires a final-test certificate.

### W3: set-mode evidence integration and belief
- **Choice.** Pool the per-view scores as `E = Σ aₖ sₖ`, with weights from a minimum-variance (generalised least squares, Aitken, 1935) solution under a correlated-noise model **constrained to be
  non-negative** (D-015); merge exact duplicates; report an effective-evidence count `n_eff`; make the pooled belief a pure function of the ledger so it is invariant to record order (D-003).
- **Why.** Several views of one object are not independent evidence, and a naive sum counts correlated views as if they were. An unconstrained minimum-variance rule can use *assumed* noise correlations to
  produce negative weights and an `n_eff` larger than the number of observations (a three-view chain with ρ = 0.7 gave 10); that is an inference about noise structure the data never validated.
  The long-only rule can only discount: dependence never creates evidence. The unconstrained rule is kept as an ablation and S4 reports how often it would have counted more.
- **Decisions.** ACCEPT / RETAIN / REVISE / REQUEST_EVIDENCE / ABSTAIN, with contradiction distinguished from uncertainty, and hysteresis against flip-flopping. Thresholds are derived on DEV-fit
  snapshots, given an explicit `n_eff_min` that is a documented design default and is *not* derived (D-016).
- **Rejected.** Order-dependent per-record weights (the previous RHAN-Bi-v1 design stored them; an audit of it found order dependence); a naive sum; a mean of probabilities.
- **Status.** Invariances (permutation, duplicate, numerical stability, ledger replay) are tested. On the smoke fixture the head makes confident wrong ACCEPTs; the dependence coefficients are priors
  unless S4 fitted them on a named DEV partition.

### W4: a decoder-free predictive model in feature space
- **Choice.** Predict the *feature* of an unseen view as a Gaussian over the residual from the last observation plus a visibility probability, with ensembles and a calibrated residual scale; no decoder
  and no pixels. The design follows the joint-embedding-predictive line of thought (LeCun, 2022; Assran et al., 2023): prediction in representation space avoids spending capacity on irrelevant
  pixel detail, and a frozen encoder makes the target fixed.
- **Why decoder-free.** A decoder adds a way to look convincing without being informative, and its output would tempt reuse as if observed. Predicting residuals relative to the last observation makes
  persistence the natural baseline and makes the model's added value measurable.
- **Findings so far.** On the simulated fixtures the learned model beat persistence and temporal averaging, but a ridge regression on the pose change was in the same neighbourhood; the predicted
  spread did not rank per-window error (D-011). Therefore no claim that the neural model is needed on real images, and the baselines are mandatory in every table.
- **The action-conditioned variant** is trained on a simulator because no action-labelled real data is attached (B-006); an identifiability audit and an ablation (a shuffled action must hurt) check
  that the action is used. The `z` read-out is not trained and is not part of any claim (D-024).

### W5: active perception chosen by information gain, not by forecasts
- **Choice.** The default planner is greedy information gain under a class-conditional observation model fitted on TRAIN data (the expected entropy reduction of the current belief; the
  Bayesian-experimental-design line of Lindley, 1956, and Chaloner and Verdinelli, 1995). The world model only contributes low-dimensional, auditable quantities (predicted visibility, pose novelty).
- **Why.** Model-based expected entropy reduction over *forecasts* rewards forecasts that confirm the current belief (in a probe: confirm +0.43 > flat −0.06 > contradict −0.39) and a
  confident-but-arbitrary forecast scores high, so it is not an information gain (D-011). All planners are compared under equal conditions (same sequences, free first view, offered views, budget; the
  condition hash is recorded).
- **Status.** On the smoke fixture no planner shows a significant advantage over greedy information gain, so the world-model ranker is opt-in (D-019).

### W6: a controller that can only propose
- **Choice.** A reasoning model, if one is used, proposes an action as strictly parsed JSON; a validator checks it against what was offered and the budget; a deterministic controller is the mandatory
  fallback; the evidence engine's verdict, not the controller's, governs when to stop (D-020).
- **Why.** A language model's output is not evidence and can fail in ways a deterministic rule cannot (malformed output, invented options, timeouts). Making the model *advisory with a guaranteed
  fallback* bounds the damage of any failure to "the deterministic choice was used". Adoption of a model-driven controller needs a pre-registered non-inferiority result (G8).
- **Status.** The harness is tested with scripted stand-ins and injected faults; no real model has been run (B-010).

### W7: causal experiments in closed, simulated worlds
- **Choice.** Exact Bayesian inference over a finite set of fully specified discrete SCMs (Pearl, 2009), experiment selection by expected information, and an explicit out-of-space guard.
- **Why.** Identification from observation alone cannot separate Markov-equivalent structures; interventions can. A *closed, finite* hypothesis space makes the inference exact and makes the claim
  checkable (the truth is known in the simulator). Everything is scoped to that space: a result outside it must be flagged, and the guard's power is reported (it is low at small budgets, D-021).
- **Status.** Simulated only. No claim about real images or systems; a real-system executor raises by design.

## Cross-cutting choices

- **Uncertainty over sequences, not images.** Confidence intervals resample whole sequences (cluster bootstrap), because the views of one object are not independent; the number of sequences needed
  for a gate is set by a power analysis on DEV rather than by a rule of thumb.
- **Resumable by construction.** Five-hour sessions are the constraint of the target machine, so determinism and resume are design requirements: data order is a function of (seed, epoch, batch
  index), checkpoints are written at optimizer-step boundaries, run identity excludes runtime-only fields.
- **Fail loudly, scope every claim.** BLOCKED is a verdict (a fact is missing), not an error; smoke and development results are labelled and excluded from evidence; unreviewed data rights withhold
  uploads rather than warn.

## References (author, year)

Aitken (1935) on generalised least squares; Assran et al. (2023) I-JEPA; Chaloner and Verdinelli (1995) Bayesian experimental design; Geifman and El-Yaniv (2017) selective classification; Guo et al.
(2017) calibration of modern networks; Kuhn (1955) the Hungarian method; Lakshminarayanan et al. (2017) deep ensembles; LeCun (2022) a path towards autonomous machine intelligence; Lee et al.
(2018) Mahalanobis out-of-distribution detection; Lindley (1956) information provided by an experiment; Locatello et al. (2020) Slot Attention; Oquab et al. (2023) DINOv2; Pearl (2009) Causality;
Reizenstein et al. (2021) CO3D; Seitzer et al. (2023) DINOSAUR; Sensoy et al. (2018) evidential deep learning.
