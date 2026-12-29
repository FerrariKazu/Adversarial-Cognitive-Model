# RHAN COMPLETE v2.2 — 2.x research preview

A modular research system for **multi-view visual intelligence**: a frozen image encoder, an object-centric representation, per-observation reliability, evidence integration with an
auditable ledger, a decoder-free predictive world model, active perception (which view to take next), a reasoning controller that can only propose, and a causal experiment engine for
simulated closed worlds — with every value labelled OBSERVED, INFERRED, PREDICTED or SIMULATED, and every claim guarded by decision rules that are frozen before the data they judge is opened.

> ## Research-preview status — read this before anything else
>
> 1. **The implementation is code-complete for its documented scope.** The subsystems, pipeline, gate machinery and tools described below exist and are documented.
> 2. **It has been tested using CPU execution and synthetic fixtures.** Automated tests pass on a synthetic fixture and CPU; multi-GPU, NCCL, fp16 and Kaggle paths have not been run.
> 3. **It has not been trained or scientifically evaluated on real data.** No component was trained on real data and no real dataset was evaluated.
> 4. **No scientific gate has passed.** A functioning gate implementation is not a passed scientific gate. No gate has a frozen threshold, and the sealed test partition has not been opened.
>
> This is a research preview, not a mature pip library and not a validated operational product. **Apache-2.0 is the proposed licence** for RHAN's own source code; owner and relevant
> rights-holder confirmation is outstanding (D-063), so the licence is not legally confirmed. A public source repository was pushed to GitHub (`FerrariKazu/rhan-complete`, commit
> `88b18eb`, tag `v2.2.0`) before that confirmation and before the publication content audit. That publication is incomplete and is being corrected locally: excluded internal files
> remain in the public Git history. No GitHub Release, PyPI package or Zenodo record was created. No dataset or model weight is bundled or uploaded. See
> [`docs/RELEASE_2X_RESEARCH_PREVIEW.md`](docs/RELEASE_2X_RESEARCH_PREVIEW.md) for the corrected candidate and publication history, and [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) for the limits.

| Item | State |
|---|---|
| Version | `rhan` 2.2.0 (2.x research-preview candidate) |
| Code licence | Apache-2.0 **proposed** ([`LICENSE`](LICENSE), [`docs/LICENSE_AND_DATA_RIGHTS.md`](docs/LICENSE_AND_DATA_RIGHTS.md)); owner and rights-holder confirmation outstanding, not legally confirmed |
| Publication state | Public source repository exists (`FerrariKazu/rhan-complete`, commit `88b18eb`, tag `v2.2.0`) but is incomplete; corrected candidate is local only; no GitHub Release, no PyPI, no Zenodo DOI |
| IMPLEMENTED | W0–W7, stages S0–S9, the public API, gates G0–G11 (machinery and development-scope measurements) and the draft G12 harness, the Kaggle layer, 12 notebooks, export and verification |
| TESTED | synthetic fixture and CPU: unit, integration, invariants, leakage, resume and synthetic-data suites; session hand-over across directories; notebooks executed in-process and, where `nbclient` and a kernel exist, in a local kernel |
| TRAINING-READY | conditional: the machinery for a first real run on Kaggle exists; the first real run is also a test of the unrun GPU/NCCL/AMP/Kaggle paths |
| TRAINED | **no** |
| SCIENTIFICALLY VALIDATED | **no** — no gate has a frozen spec or a real-data verdict |

## Capability status

### Functional implementations (tested on CPU and synthetic fixtures)

| Area | What is functional | Scope of the evidence |
|---|---|---|
| Feature pipeline (W0) | frozen-encoder adapters, feature cache, extraction resume | stand-in encoder on synthetic data; pinned DINOv2 parity unrun (B-001, B-005) |
| Reliability (W2) | calibration, selective risk, certificates, shift checks | development-scope certificates on synthetic data |
| Evidence and belief (W3) | set-mode integration, dependence model, belief engine, hash-chained ledger | invariants and synthetic data; priors are unfitted unless named DEV |
| Passive world model (W4) | decoder-free predictor and baselines | simulated and synthetic windows; ridge baseline comparable |
| Active perception (W5) | planners compared under equal conditions | simulated replay; no planner advantage on the smoke fixture (D-019) |
| Controller harness (W6) | propose-only validator, deterministic fallback, model adapters | scripted stand-ins and injected faults only |
| Causal engine (W7) | exact inference over closed simulated hypothesis spaces | simulated closed worlds only |
| Gates, vault, export, CLI | G0–G11 specs, collectors, freeze/look vault, export with rights policy | smoke/development scope; `counts_as_evidence = False` |
| Kaggle and notebooks | session budget, hand-over, 12 notebooks, local execution | across directories and local kernel; never run on Kaggle |
| V2 layers | open-set rule, replay recorder/viewer, explanation layer, conversation layer, refinement protocol | synthetic/headless only; G11 limitation below |
| Real-IAD reader | local index reader, sample/view grouping, split-leak checks, evaluation wrapper | fixture tests only; dataset terms unreviewed (B-004 pattern) |
| G12 harness (draft) | fixture generator, combination-disjoint split builder, relation head, baselines B0–B4, local adapters | generated fixture only, off by default; dataset terms unread |

### Experimental implementations (limited evidence)

| Area | What exists | Limit |
|---|---|---|
| Semantic head (S1) | per-view head over an assumed schema (`stage1b-v1`) | external Stage 1B compatibility unverified (B-001, B-009) |
| Object representation (S2) | masks, pooling, slots, tracking | slots seed-sensitive; G2 inconclusive on synthetic data (D-010) |
| Action-conditioned world model (S6) | trainable on the built-in simulator | no action-labelled real data (B-006) |
| Learned planner (S7) | world-model-shrunk ranker, latent-planner arm | G7 ships as a documented limitation: [`docs/G7_LIMITATION_REPORT.md`](docs/G7_LIMITATION_REPORT.md) |
| Real-model controller (S8) | adapter and smoke harness | no real language model passed a gate that could pass (B-010) |
| Open-set rejection (S10) | combined unfamiliarity rule | G11 ships as a documented limitation: [`docs/G11_LIMITATION_REPORT.md`](docs/G11_LIMITATION_REPORT.md) |
| G12 infrastructure | relation head, baselines, adapters, harness | draft only; no real data, no frozen threshold; [`docs/G12_SPEC.md`](docs/G12_SPEC.md) |
| Looped world model, encoder bench, AnyUp | code paths exist | need real weights or hardware that this workspace lacks |

### Unresolved blockers

| ID | What is needed |
|---|---|
| B-001 | Stage 1B interface specification (external compatibility; `stage1b-v1` is the project's own schema) |
| B-002 | a GPU run: AMP/fp16, NCCL, multi-GPU paths are tested on CPU/gloo only |
| B-003 | the CO3D adapter has not read a real dataset download |
| B-004 | CO3D dataset-specific terms not read; other dataset terms are reviewed case by case |
| B-005 | pinned encoder weights file and its SHA-256 not recorded here |
| B-006 | action-labelled real data for the action-conditioned world model |
| B-007 | DINOv3 licence decision and dataset-overlap audit |
| B-008 | V-JEPA 2.1 licence decision and dataset-overlap audit |
| B-009 | Stage 1B conformance fixtures (consequence of B-001) |
| B-010 | a real open language model exercised for the controller and a passed G8 gate |
| B-011 | a real-system executor and approved protocol for the causal engine |

Full text: [`BLOCKERS.md`](BLOCKERS.md).

## Quick start (smoke profile, no GPU, no data)

```bash
pip install -e ".[dev]"
python -m rhan.orchestration.cli train --config configs/integrated/smoke_cpu.yaml --run-dir /tmp/rhan-smoke
python -m rhan.orchestration.cli status --run-dir /tmp/rhan-smoke
python -m rhan.orchestration.cli validate --run-dir /tmp/rhan-smoke        # gate reports (scope smoke: counts_as_evidence = false)
python examples/multi_view_sequence.py --run-dir /tmp/rhan-smoke            # the public API on the finished run
```

For Kaggle (2 × T4, resumable five-hour sessions) start with [`kaggle/README.md`](kaggle/README.md) and `notebooks/00_environment_preflight.ipynb`.

## What is where

| Path | Contents |
|---|---|
| `rhan/` | the package: `encoders` `datasets` `objects` `reliability` `evidence` `belief` `ledger` `world_model` `active_perception` `controller` `causal` `simulator` `evaluation` `orchestration` `api` `storage` `training` `kaggle` `core`, plus V2 layers and the draft `compositional` harness |
| `configs/` | one YAML per subsystem and profile (`smoke_cpu`, `kaggle_t4x2`) plus the integrated ones; see `configs/README.md` |
| `notebooks/` | 12 notebooks (00 preflight … 11 complete-system evaluation), generated by `scripts/make_notebooks.py`; each shows its command-line equivalent |
| `kaggle/` | runnable wrappers for the Kaggle layer (a script directory, deliberately not a package) |
| `scripts/` | thin wrappers for the orchestrator commands, plus the standalone tools listed below |

### Standalone tools in `scripts/`

| Script | What it does |
|---|---|
| `scripts/make_notebooks.py` | generates the twelve notebooks (`--check` fails if a committed notebook differs) |
| `scripts/make_manifest.py` | writes `IMPLEMENTATION_MANIFEST.md` and `MANIFEST.sha256` |
| `scripts/smoke_controller_llm.py` | replays DEV sequences with a named model proposing through the guarded controller path |
| `scripts/headroom_probe.py` | multinomial probe of single-view vs fused accuracy over a degradation ladder |
| `scripts/g8_at_scale.py` | S8 controller comparison for several small models against pre-registered margins |
| `scripts/freeze_thresholds.py` | freezes a cleaned threshold file into a run's `prereg/frozen_specs.json` |
| `scripts/controller_audit_report.py` | reports stop-proposal, ignored-ACCEPT, fallback and truncation rates |
| `scripts/make_replay.py` | builds a `rhan-replay/1` recording of a finished session |
| `scripts/check_wheel_clean.py` | checks the built wheel contains no stray files |
| `scripts/demo_dev.py` | offline demonstration of the development-scope evaluation |
| `scripts/g7_latent_planner_arm.py` | runs the latent-planner arm on S7 replay episodes and reports G7 |
| `scripts/g12_harness.py` | runs the G12 draft fixture harness (scope smoke, no threshold, `counts_as_evidence=false`) |
| `scripts/loopmap_probe.py` | probes the loop-map geometry backend hand-off |
| `scripts/make_results_table.py` | generates the results table from a run directory |
| `scripts/make_rhan_v13_architecture.py` | draws the V1.3 architecture diagram |
| `scripts/make_rhan_v13_architecture_v2.py` | draws the V1.3 architecture diagram (variant) |

| Path | Contents |
|---|---|
| `examples/` | seven short programs using the public API on a finished run |
| `tests/` | `unit`, `integration`, `invariants`, `leakage`, `resume`, `synthetic` |
| `docs/` | architecture, research justification, scientific gates, model card, limitations, installation, licence and data rights, G1/G7/G11/G12 documents, release notes |
| `BLOCKERS.md`, `IMPLEMENTATION_DECISIONS.md`, `IMPLEMENTATION_MANIFEST.md`, `CHANGELOG.md` | open facts that need a person; reversible engineering decisions (D-0xx); the file inventory with hashes; release history |

## Commands

`python -m rhan.orchestration.cli <command>` (or `rhan <command>` after installing):

| Command | What it does |
|---|---|
| `preflight` | can this machine start the run? (packages, GPUs and an NCCL/fp16 smoke test, RAM, disk, data paths, encoder pin) |
| `audit-data` | layout, sequence-level partition and rights, before any extraction time is spent |
| `extract-features` | stage S0 only |
| `train` / `resume` | run the stages (`--stages`, `--upto`, `--force`, `--max-session-hours`); a pause at the session limit exits 75 and `resume` continues |
| `status` | stage table of a run |
| `validate` | gate reports; `--template` writes the spec template, `--specs` supplies frozen thresholds |
| `evaluate` | the integrated system on a partition (`dev`, or the sealed `test` with a frozen spec and `--confirm-single-look`) |
| `export` / `verify-artifacts` | a hash-anchored bundle that withholds what the data-rights policy does not allow; re-hash a bundle or a run |
| `blockers` | the open blockers |

Exit codes: 0 done · 1 failed · 2 blocked or invalid configuration · 75 paused (not a failure) · 130 interrupted.

## Principles the code enforces

- **Provenance is structural**: only OBSERVED records enter the evidence ledger; predictions, proposals and simulations cannot.
- **Evidence is a score**, never silently a likelihood ratio; nothing is "calibrated" without a passed certificate.
- **Compare before you commit**: every learned component sits beside a simple baseline on identical inputs; defaults follow the evidence (e.g. the planner default is model-free).
- **Decide before you look**: gate thresholds are frozen with a declared origin before the sealed partition is opened, once per gate. No threshold ships.
- **Resume is exact**: a run cut at a session limit and continued elsewhere ends with the same stage results as one done in one go (tested on the CPU).
- **Fail loudly**: BLOCKED (a fact is missing) is a verdict with a reason, not a crash; mechanics-only runs are labelled so they cannot be mistaken for real ones.

## Boundaries of this build

This is an isolated codebase. It does not import or modify the historical Stage 0A experiment, Stage 0B, the RHAN-IM history or RHAN-Bi-v1. It downloads no dataset and no model weights,
bundles no dataset and no model weight, and uploads nothing. Third-party datasets and models keep their own terms ([`docs/LICENSE_AND_DATA_RIGHTS.md`](docs/LICENSE_AND_DATA_RIGHTS.md)).

## Documentation

[Architecture](docs/ARCHITECTURE.md) · [Research justification](docs/RESEARCH_JUSTIFICATION.md) · [Scientific gates](docs/SCIENTIFIC_GATES.md) · [Model card](docs/MODEL_CARD.md) ·
[Limitations](docs/LIMITATIONS.md) · [Installation](docs/INSTALLATION.md) · [Licences and data rights](docs/LICENSE_AND_DATA_RIGHTS.md) · [Release notes](docs/RELEASE_2X_RESEARCH_PREVIEW.md) ·
[G1 threshold specification](docs/G1_THRESHOLD_SPEC.md) · [G7 limitation report](docs/G7_LIMITATION_REPORT.md) · [G11 limitation report](docs/G11_LIMITATION_REPORT.md) · [G12 spec](docs/G12_SPEC.md) ·
[Kaggle](kaggle/README.md) · [Configs](configs/README.md) · [Blockers](BLOCKERS.md) · [Decisions](IMPLEMENTATION_DECISIONS.md) · [Changelog](CHANGELOG.md)
