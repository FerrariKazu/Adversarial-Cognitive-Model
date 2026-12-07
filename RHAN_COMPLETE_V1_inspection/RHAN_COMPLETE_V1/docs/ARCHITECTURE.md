# Architecture

RHAN COMPLETE v1 is a pipeline of ten resumable stages (S0–S9) that train and measure eight subsystems (W0–W7), and a small public API (`rhan.api`) that runs the trained system on a stream of
views. This document says what each part is, what it may and may not do, and how the parts are tied together. What has *not* been demonstrated is in [`LIMITATIONS.md`](LIMITATIONS.md); the
statistical decision rules are in [`SCIENTIFIC_GATES.md`](SCIENTIFIC_GATES.md).

```mermaid
flowchart LR
    IMG[(images)] --> W0["W0 frozen encoder<br/>feature cache"]
    W0 --> W1["W1 object-centric<br/>representation"]
    W1 --> W2["W2 per-observation<br/>evidence + reliability"]
    W2 -->|"OBSERVED evidence records"| L[("hash-chained<br/>evidence ledger")]
    L --> W3["W3 evidence integration<br/>belief + decision"]
    W3 -->|"ACCEPT / RETAIN / REVISE<br/>REQUEST_EVIDENCE / ABSTAIN"| OUT([decision])
    W1 --> W4["W4 predictive world model<br/>(decoder-free)"]
    W4 -.->|"PREDICTED, never evidence"| W5["W5 active perception<br/>choose next view"]
    W3 --> W5
    W5 --> W6["W6 reasoning controller<br/>proposes only"]
    W6 -.->|"proposal"| W5
    W5 -->|"acquire view"| IMG
    W7["W7 causal experimental engine<br/>(simulated, closed space)"] -.->|"SIMULATED, separate ledger"| SIM[(simulated outcomes)]
```

Solid arrows carry observed evidence; dashed arrows carry predictions, proposals or simulations, which are structurally unable to become evidence (see "Provenance" below).

## Subsystems

| | Package | What it does | Key guarantees |
|---|---|---|---|
| **W0** | `rhan/encoders`, `rhan/datasets` | A **frozen** DINOv2 ViT-B/14 encoder (`timm/vit_base_patch14_dinov2.lvd142m`, pinned revision) is run once over all images into a sharded, hash-verified, resumable feature cache with per-row provenance. Datasets are read through adapters (CO3D layout, a synthetic generator); splits are by **sequence**. | encoder never trained; every cache shard has a receipt; resume is by shard; the image-content hash is bound at decode time |
| **W1** | `rhan/objects` | Object-centric representation on frozen patch tokens: a learned foreground **mask head** (predicted masks), pooling baselines (CLS, mask-pooled, ROI), Slot Attention (DINOSAUR-style feature reconstruction), a pose-aware object encoder (identity code plus view code), a Hungarian tracker, and typed `ObjectState` construction. A comparison harness measures every arm on identical features. | ground-truth masks are an ablation only and are refused in production (`masks.py` guard); the state carries provenance on every field |
| **W2** | `rhan/reliability` | Per-observation evidence and reliability: a semantic head's logits become a score; temperature/vector calibrators fitted on the CALIB partition; deep ensembles; an evidential (Dirichlet) head; a learned error predictor; a class-conditional Mahalanobis shift indicator; selective-risk thresholds; heuristic quality/visibility estimators. A **certificate** with a scope is the only route to `ReliabilityStatus.VALIDATED`. | evidence is a score, never silently a likelihood ratio; nothing is "calibrated" without a passed certificate; every number is reported on data disjoint from its fit |
| **W3** | `rhan/evidence`, `rhan/belief`, `rhan/ledger` | Evidence integration and belief. Set-mode pooling `E = Σ aₖ sₖ` with **long-only** information weights (dependence can discount, never create evidence), exact-duplicate merging, an effective-evidence count `n_eff`, dependence estimation, thresholds derived on DEV, and the decision protocol ACCEPT / RETAIN / REVISE / REQUEST_EVIDENCE / ABSTAIN with contradiction handling. The **ledger** is append-only and hash-chained (optional per-entry HMAC and an external anchor). | belief is a pure function of the ledger; the result is invariant to record order; the ledger admits only `OBSERVED` records and refuses records whose mask source is the ground-truth oracle (`LeakageError`) |
| **W4** | `rhan/world_model` | A compact **decoder-free** predictive model in frozen-feature space: given the last observations of an object and a query camera pose, a Gaussian over the feature residual plus a visibility probability. Passive and action-conditioned variants; ensembles; residual-scale calibration; mandatory non-neural baselines on identical windows; an amortised expected-information head; an action-identifiability audit. | no pixel generation; outputs are `PREDICTED` (or `SIMULATED`) and `LatentState.as_evidence_record` always raises |
| **W5** | `rhan/active_perception` | Chooses which view to observe next under a cost budget: random, fixed, max-uncertainty, greedy information gain (default), and a world-model-shrunk ranker (opt-in), evaluated by a harness that fixes sequences, the free first view, the offered views and the budget (**equal-conditions hash**). | planners see no labels and no future views; cost accounting is exact; the budget is never exceeded; stop and abstain are always available |
| **W6** | `rhan/controller` | A reasoning controller **proposes** a next action as typed, strictly parsed JSON; a validator checks the proposal against what was offered; a **guarded controller** adds a circuit breaker, a tamper-evident audit log and a mandatory **deterministic fallback**. A non-inferiority gate decides whether a model-driven controller may replace the deterministic one. | proposals never become evidence; every failure falls back; the evidence engine's verdict governs the stop (D-020); no proprietary runtime dependency |
| **W7** | `rhan/causal` | The Causal Experimental Engine: exact Bayesian inference over a **closed, finite** set of discrete structural causal models, experiment selection, an out-of-space guard and a tamper-evident audit log, on a simulated testbed. | outcomes only from executors; a real-system executor raises by design; every result is `SIMULATED` and scoped to the closed hypothesis space |

Supporting packages: `rhan/perception` (the semantic head and linear probe that S1 trains), `rhan/core` (typed contracts, config, hashing, provenance, seeding, errors), `rhan/training` (resumable trainer, checkpoints, sampler, GPU helpers, the multi-process
launcher), `rhan/storage` (local, Kaggle and private Hugging Face backends with a rights policy), `rhan/evaluation` (gates, collectors, blockers, statistics), `rhan/simulator`
(controlled view worlds and causal fixtures), `rhan/orchestration` (stages, runner, CLI), `rhan/api` (the facade) and `rhan/kaggle` (sessions, hand-over, notebook helpers).

## Stages

Each stage is a function of a `StageContext` that reads earlier stages' outputs, writes files into its own directory, and returns a manifest. The runner decides whether to skip, resume or run it.

| Stage | Subsystem | Requires | Trains | Supplies evidence for |
|---|---|---|---|---|
| S0 | W0 data, frozen-encoder features, splits, audit | — | no | G0, G1 |
| S1 | W0 semantic head on global features (Stage-1B-style per-view logits) | S0 | yes | G1 |
| S2 | W1 mask head, pooling arms, object head (and an optional object encoder) | S0 | yes | G2 |
| S3 | W2 calibration, ensemble, error predictor, shift, selective risk | S0, the logits stage | yes | G3 |
| S4 | W3 integration, dependence, belief revision, thresholds | S0, the logits stage, S3 | no | G4, G5 |
| S5 | W4 passive world model | S0 (and S2 when features come from it) | yes | G6 |
| S6 | W4 action-conditioned world model (simulator only) | — | yes | G6 |
| S7 | W5 equal-conditions policy comparison | S0, S1/S2, S4, S5 (and S6 when simulated episodes are used) | no | G7 |
| S8 | W6 controller harness (scripted stand-ins, fault injection) | S0, S1, S2, S4, S5, S7 | no | G8 |
| S9 | W7 causal engine and the integrated system | all earlier stages | no | G9, G10 |

A stage that cannot run for a reason that is a *fact about the inputs* (for example, S7 when the feature spaces of S4, S5 and the replay pool disagree) returns **BLOCKED** with the exact
reason and exit code 2; that is not a failure.

### Run directory

```
<run>/RUN.json                 run identity: name, config hash, seed
<run>/run_config.json          the resolved configuration
<run>/stages/<Sx_name>/        one directory per stage
    manifest.json              status, scope, metrics, invariants, claims, outputs {file: sha256}, digest
    ckpt_*/                    rolling and final checkpoints (SHA-256 sidecars)
    log.jsonl                  structured log
<run>/gates/                   gate reports, spec_template.json
<run>/evaluation/<tag>/        evaluate output (G10 report)
<run>/vault/ledger.jsonl       sealed-partition freezes and looks (hash-chained)
<run>/export/<bundle>/         export bundles (MANIFEST.sha256)
<run>/preflight/, audit/preaudit.json, sessions.jsonl, sessions.md
```

### Identity, skipping and resuming

A run's identity is a hash of its *resolved* configuration with runtime-only fields (paths, workers, devices, session limits, logging cadence) removed (D-025): moving a run between machines or sessions
does not change it, any scientific field does. A stage is **skipped** when its manifest is DONE and its recorded input digests still match; **resumed** from its last checkpoint when PAUSED; **stale**
when an upstream digest changed. Training is resumable at optimizer-step granularity with data order a function of (seed, epoch, batch index), so a resumed run reproduces an uninterrupted one
(tested bit-exactly on the CPU). Stage status: PENDING, RUNNING, PAUSED, DONE, FAILED, BLOCKED, STALE. Exit codes: 0 done, 1 failed, 2 blocked or invalid configuration, 75 paused, 130 interrupted.

## Provenance and the evidence boundary

Every value that crosses a subsystem boundary carries a provenance from `{OBSERVED, INFERRED, PREDICTED, SIMULATED}`.

- Only `OBSERVED` records can be appended to the evidence ledger. `PREDICTED` outputs of W4, `SIMULATED` outcomes of W7 and anything a controller proposes are structurally refused
  (`LeakageError`/provenance errors), and each refusal has an executed test, not only an assertion in prose.
- Ground-truth masks may be used to *measure* an oracle ablation, never in a production path; a record built from them is refused by the ledger.
- Evidence is a score. The integrator never converts a confidence into a likelihood ratio on its own, and an output is `UNVALIDATED` unless a certificate in the registry says otherwise.

## The public API

```python
from rhan.api.pipeline import RHANSystem, ViewSpec
from rhan.api.replay import ReplayWorld, drive

system = RHANSystem.from_run("runs/smoke")            # loads the trained heads, reliability models, belief engine, world model, planner
s = system.session("object-17")                       # one object, one ledger
s.observe(features, frame_id=0, camera=cam, visibility=1.0, quality=1.0, cid=-1, cost=0.0, budget_remaining=5)   # appends one OBSERVED record
d = s.decide()                                        # SessionDecision: ACCEPT / RETAIN / REVISE / REQUEST_EVIDENCE / ABSTAIN, belief, n_eff
plan = s.plan([ViewSpec(...), ...], remaining_cost=3.0)   # which offered view next (default planner: greedy information gain)
fc = s.forecast([cam_a, cam_b], [3, 4])              # PREDICTED features/visibility for unseen views; never evidence
final = s.finalize()
```

`drive(system, world, mode="plan" | Policy)` runs a session against a recorded `ReplayWorld` (the evaluator's stand-in for the physical world). `describe()` returns strict JSON describing what the
system was built from (stage digests). The default planner is model-free greedy information gain (D-019); the default controller is the deterministic one. `examples/` shows each use.

## Multi-GPU and Kaggle

The pipeline runner stays **one process**: it alone decides skip/resume/record and writes manifests. Work that can use two GPUs runs in worker processes started by the function that needs it
(`ddp: spawn` for the trainers marked spawnable, shard-parallel extraction with `data.num_gpus`); a session stop reaches workers through a stop file, and a failed worker raises `SpawnError` in the
controller (D-024). On Kaggle a session's output (`/kaggle/working`) is sealed into a state file of SHA-256 hashes and restored, verified, in the next session
([`kaggle/README.md`](../kaggle/README.md)). Both are tested on the CPU only.

## Storage and export

`rhan/storage` offers a local backend, the Kaggle output directory and a private Hugging Face backend behind one interface, routed by artifact category, with an upload policy that never uploads raw
images and withholds derived artifacts of datasets whose rights have not been reviewed ([`LICENSE_AND_DATA_RIGHTS.md`](LICENSE_AND_DATA_RIGHTS.md)). `rhan export` builds a hash-anchored
bundle; `rhan verify-artifacts` re-hashes it.

## Extension points

A new encoder is an adapter in `rhan/encoders/adapters.py` (a licence-restricted one must refuse to load until a person supplies a decision, as the DINOv3 and V-JEPA slots do). A new dataset is an
adapter in `rhan/datasets`. A new world-model or planner is added behind the existing baselines and equal-conditions harness, so it is compared before it is trusted. A model-driven controller is an
`adapter` plus the `gate` (non-inferiority against the deterministic controller). A new gate is data (`GateSpec`) plus a collector that reads manifests.
