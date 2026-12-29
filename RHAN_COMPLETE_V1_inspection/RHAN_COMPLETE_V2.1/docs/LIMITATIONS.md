# Limitations

Everything here is a known property of this build, written so that nobody has to discover it by being surprised. The open blockers are in [`BLOCKERS.md`](../BLOCKERS.md);
decisions that shaped the behaviour described here are in [`IMPLEMENTATION_DECISIONS.md`](../IMPLEMENTATION_DECISIONS.md) (referred to as D-0xx).

## 1. What has and has not been done

**Nothing has been trained on real data, and nothing is scientifically validated.** The code was built and tested on a synthetic fixture on a CPU. Every number a run of the
smoke configuration prints is a measurement of a synthetic fixture and carries scope `smoke`; its gate reports have `counts_as_evidence = False`. No research gate has passed.
This 2.2.0 build is a research-preview candidate (see [`RELEASE_2X_RESEARCH_PREVIEW.md`](RELEASE_2X_RESEARCH_PREVIEW.md)).
The readiness of each module is in the table at the end of this file.

| Not done | Why it matters |
|---|---|
| no run on real images (the CO3D adapter was written from public documentation and never read a real download, B-003) | layout surprises are likely on first contact; the first real `audit-data` is the test |
| no run on a GPU: fp16 autocast, NCCL all-reduce, per-GPU memory and speed are untested (B-002) | the code paths exist and CPU/gloo-tested analogues pass; whether they work on 2 × T4 is unknown |
| the pinned encoder's weights file has not been hashed or compared with Stage 0A (B-005) | gate G1 stays BLOCKED; without weights S0 uses a random stand-in encoder |
| Stage 1B conformance (B-001, B-009) | the project now ships its own Stage 1B schema (`stage1b-v1`) and bundled fixtures; `stage1b_conformance` is evaluated by `run_conformance()` and G10 no longer requires B-001/B-009. True compatibility with an external Stage 1B producer remains unverified |
| no action-labelled real data (B-006) | the action-conditioned world model (S6) is trained on a simulator only |
| no real open language model exercised for the controller (B-010) | the default system decides with the deterministic controller; "model-driven controller" is untested beyond scripted stand-ins |
| the causal engine runs on simulated closed-space models only (B-011) | it says nothing about real images or real systems |
| no gate has a frozen spec | every gate with criteria is BLOCKED by design until a person freezes thresholds derived on development data and takes one look at the sealed partition. G1 has a proposal only ([`G1_THRESHOLD_SPEC.md`](G1_THRESHOLD_SPEC.md)); G12 has a draft fixture harness only ([`G12_SPEC.md`](G12_SPEC.md)) |
| G7 and G11 are documented limitations | no learned planner beats greedy information gain on the evaluated episodes, and the open-set rule trades known coverage for novel rejection; see [`G7_LIMITATION_REPORT.md`](G7_LIMITATION_REPORT.md) and [`G11_LIMITATION_REPORT.md`](G11_LIMITATION_REPORT.md) |
| the sealed-test path exists on the command line for **gate G10 only** | G0–G9 can produce development-scope reports and nothing that counts as evidence; the vault supports final-test reports for every gate, but no per-subsystem evaluator takes a look (details and the procedure in [`SCIENTIFIC_GATES.md`](SCIENTIFIC_GATES.md)). This is the largest unbuilt piece of the gate programme and is **not** in the blocker registry, because it is work, not a missing fact |
| Kaggle itself was never run | the notebooks are tested on the smoke profile by an in-process executor and, where `nbclient` and a kernel are installed, in a real Jupyter kernel on a CPU machine (all twelve ran in order in one such run); the hand-over between sessions is tested across directories, not on Kaggle |

## 2. Properties of specific components

**Evidence and belief (W2, W3)**
- Evidence is a *score*. It is never silently converted to a likelihood ratio, and nothing is called *calibrated* without a passed certificate. Certificates produced by a stage run
  are `DEVELOPMENT` scope with documented-default criteria, so the stage's own records resolve to `UNVALIDATED`.
- The pooling weights are *long-only*: dependence can discount evidence, never create it (D-015). That is a conservative design choice, not a derived optimum; an unconstrained
  rule is kept as an ablation and S4 reports how often it would have counted more independent observations.
- Dependence coefficients are documented priors (`HEURISTIC_UNFITTED`) unless S4 fitted them on a named DEV partition. The near-duplicate thresholds (cosine 0.995, view 0.99, time 0.99) are
  documented defaults.
- `n_eff_min` (the effective evidence an ACCEPT needs; default 1.5) is a design default and is **not derived** (D-016). The accept threshold and margin are derived on DEV-fit
  snapshots *given* it, and S4 refuses to derive them (documented defaults, noted) when there are too few unblocked snapshots.
- On the smoke fixture the semantic head makes confident wrong ACCEPTs. That shows the decision protocol works as built and the fixture's head is poor; it is a finding, not a bug
  that was tuned away.
- Image-quality and exposure estimators are heuristics and are marked UNVALIDATED.

**World model (W4)**
- It predicts frozen-feature residuals, not pixels, and has no decoder. Its outputs are `PREDICTED` and can never enter the evidence ledger (checked by code and tests).
- **The `d_latent` read-out `z` is not a learned latent.** It has no training target; under multi-process training it enters the loss with weight zero only so that every output takes
  part in the loss (D-024). Nothing reads it, and nothing should be built on it.
- The passive model describes how a *captured* object's representation changes with viewpoint; it says nothing about what an action would cause. The action-conditioned model
  was trained on a simulator (B-006) and transfers nowhere.
- On the simulated fixtures a ridge regression on the pose change was in the same neighbourhood as the learned model (the fixture's view dependence is linear), so **no claim is made that the
  neural predictor is needed on real images**; baselines stay mandatory comparators in every W4 table. The predicted spread did not rank per-window error (Spearman about 0): the
  residual-scale calibration restores *marginal* interval coverage only, not conditional validity (D-011).
- Model-based expected entropy reduction over forecasts rewards forecasts that confirm the current belief, so it is not an information gain and is not used as the planning
  objective; the world model supplies only low-dimensional, auditable quantities (predicted visibility, pose novelty).
- The action-identifiability audit is a necessary-condition check: confounders that are not in the logged data cannot be detected from it.

**Active perception and controller (W5, W6)**
- The default planner is the model-free greedy information-gain ranker (D-019). The world-model-shrunk ranker is opt-in: on the smoke fixture no planner shows a significant advantage
  over greedy information gain, and no gate result supports it.
- Planners do not see feature redundancy of a *candidate* view, because its features are hidden before acquisition (D-017). That is a limitation, not a leak.
- The controller proposes; the evidence engine decides (D-020). The text a model reads is quantised to 6 decimals (D-018), so a choice cannot flip on noise below that.
- The vision-language path (images into the model) is not implemented.

**Causal engine (W7)**
- The hypothesis space is closed and finite; a truth outside it is flagged only by a goodness-of-fit guard, which has **low power at the small in-space experiment budget** (D-021). In the
  smoke measurement (simulated, 16 runs) a collider truth was flagged in 0.188 [0.066, 0.430] of runs at that budget and was falsely identified as an in-space hypothesis in 0.750
  [0.505, 0.898]; with a data-rich protocol it was flagged in 1.000 [0.806, 1.000]. Reported, not tuned away; this is why the conclusion rule stays an `UNVALIDATED` default.
- No real-system executor exists by design (`RealWorldExecutor` raises); using one requires a person's approval and a safety review.

**Training and hardware**
- Under multi-process training the object encoder's contrastive loss uses per-device in-batch negatives (no all-gather), so its effective negatives differ from a single-process run.
  The per-device batch times the world size must not exceed the dataset size; a clear error says so.
- Two-process training was tested only with two CPU workers on the gloo backend (mechanism, a quality floor against single-process training, pause/resume weight equality).
- Training resumes bit-exactly at optimizer-step boundaries on the machine it was tested on; bit-exactness across different hardware or library versions is not claimed.
- Checkpoints are loaded with `weights_only=False` because they carry RNG and sampler state, and only after their SHA-256 sidecar verifies (D-009): treat a checkpoint from an unknown
  source as code, not data.

**Integrity and governance**
- The evidence ledger is a hash chain with an optional HMAC and an external anchor. It detects edits that are inconsistent with the chain; someone who can rewrite the whole ledger
  and its anchor can forge one.
- The sealed-test vault is **bookkeeping, not access control**: it records freezes and looks, fails closed on an inconsistent record, and stamps every look, but anyone with file
  access can read the test partition's ids. It makes an unrecorded look detectable if the vault's state is anchored outside the run directory.
- A manifest, an export `MANIFEST.sha256` and a Kaggle hand-over state file each vouch only for *content* (what the files hash to), not for *who* made them.

**Kaggle**
- Kaggle's per-session limit and weekly quota cannot be read from inside a notebook; the session budget (default 5 h minus a 20-minute safety margin) is a number you set.
- A session killed hard leaves the last rolling checkpoint, not a clean pause.
- The output cap used here is 18 GiB of Kaggle's roughly 20 GiB.

## 3. Readiness (this build)

Vocabulary: IMPLEMENTED (the code exists) / TESTED (automated tests pass on the synthetic fixture and CPU) / TRAINING-READY (a person can start a real training run) /
TRAINED (a training run on real data completed) / SCIENTIFICALLY VALIDATED (a frozen gate passed on the sealed test partition). The last two are empty on purpose.

The final verdict table is regenerated with the manifest at the end of the build; see [`../IMPLEMENTATION_MANIFEST.md`](../IMPLEMENTATION_MANIFEST.md).
