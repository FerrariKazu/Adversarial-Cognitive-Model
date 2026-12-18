# PROGRESS — RHAN_COMPLETE_V2.1

Resume protocol: read this file, IMPLEMENTATION_DECISIONS.md, BLOCKERS.md, IMPLEMENTATION_MANIFEST.md in that order.
Work location: /home/claude/RHAN_COMPLETE_V2.1 (isolated; nothing pushed anywhere). Sandbox has torch 2.15 CPU, timm, scipy, pytest.
Run tests: `cd /home/claude/RHAN_COMPLETE_V2.1 && PYTHONPATH=tests:. python3 -m pytest tests -q`
Status vocabulary: IMPLEMENTED / TESTED / TRAINING-READY / TRAINED / SCIENTIFICALLY VALIDATED / BLOCKED.
Nothing is TRAINED or SCIENTIFICALLY VALIDATED (no training campaign was run, by instruction).

## Phase status (as of 2026-12-07)
All ten phases are complete as far as this workspace can take them. "Complete" means written, tested on the synthetic fixture and CPU, and documented, with every limit stated; it does **not** mean trained or validated.

| Phase | State |
|---|---|
| 1 audit/contracts | DONE: Stage 0A code read; contracts embodied in `rhan/core/types.py`; written up in `docs/ARCHITECTURE.md` |
| 2 foundation | DONE+TESTED: core, ledger, storage, training infrastructure (resume, DDP on gloo), encoders + feature store, datasets (synthetic, CO3D adapter on a fake tree only), benchmark |
| 3 W0/W1 | DONE+TESTED on synthetic fixtures (D-010) |
| 4 W2/W3 | DONE+TESTED |
| 5 W4 | DONE+TESTED on simulated data (D-011) |
| 6 W5 | DONE+TESTED on simulated data (D-012) |
| 7 W6/W7 | DONE+TESTED with scripted models and simulated closed spaces (D-013, D-014, D-020, D-021); real language model not run (B-010) |
| 8 integration | DONE+TESTED: gates G0-G10 machinery, facade, orchestration S0-S9, preflight, preaudit, export/verify, evaluate, CLI, 20 configs, scripts, examples |
| 9 Kaggle | DONE+TESTED off Kaggle: session budget, sealed hand-over/restore (tested across directories), 12 generated notebooks (in-process executor and a real local Jupyter kernel); never run on Kaggle |
| 10 docs/gates/manifest/verdict | DONE: README, INSTALLATION, ARCHITECTURE, RESEARCH_JUSTIFICATION, SCIENTIFIC_GATES, MODEL_CARD, LIMITATIONS, LICENSE_AND_DATA_RIGHTS (all mechanically checked), IMPLEMENTATION_MANIFEST with the readiness table, MANIFEST.sha256, lint cleanup, wheel build check |

## V2.0 additions (2026-12-17)
DONE+TESTED (synthetic/headless only): controller prompt v2 + behaviour report (D-050), open-set rejection S10/G11 (D-060), replay recorder + geometry backends + static 3D viewer (D-061), explanation layer (D-062).
NOT in V2.0: see the V2 section of BLOCKERS.md. Overall: about 98% of the V1 build is done; the science is still open (G2, G4, G7, G8 spend, unseen-part detection, sealed test); V2 phases 4, 5, 9-14 remain.

## If you are resuming this work (next actions, in order)
1. Read `docs/LIMITATIONS.md`, `BLOCKERS.md` and `IMPLEMENTATION_MANIFEST.md`. Nothing is TRAINED or SCIENTIFICALLY VALIDATED.
2. Decisions only a person can make (listed in `BLOCKERS.md`): a code licence; the dataset's terms (B-004); the pinned encoder weights file and its SHA-256 (B-005); the Stage 1B interface specification (B-001, B-009); which language model, if any, to try as controller (B-010).
3. First contact with real data: `python -m rhan.orchestration.cli audit-data` then `preflight --expect-gpus 2 --deep` on the Kaggle machine, then the notebooks in order. Treat the first GPU run as a test of the machinery (B-002).
4. Build the missing piece of the gate programme: sealed-test evaluators for G0-G9 (only G10 has one). Without them no gate other than G10 can produce evidence from this build, and G10 itself is BLOCKED.
5. Freeze gate thresholds on development data (`GateSpec.freeze(..., derivation="dev-derived:<id>")`) before opening the sealed partition, once per gate.
Regenerate the manifest (`python scripts/make_manifest.py`) as the last step of any edit; `tests/unit/test_manifest.py` fails otherwise.
Stage map (0-9): S0 features(W0) | S1 semantic head | S2 object representation(W1) | S3 reliability(W2) | S4 evidence(W3: dependence, thresholds) | S5 world passive(W4) | S6 world action(W4) | S7 active perception(W5) | S8 controller(W6) | S9 integrated(W7 + system). Gates: G0 data, G1 W0, G2 W1, G3 W2, G4 W3-integration, G5 W3-belief, G6 W4, G7 W5, G8 W6, G9 W7, G10 integrated. Notebooks 00-11: preflight, data_audit, feature_extraction, object_representation, reliability, evidence_integration, world_model_passive, world_model_action, active_perception, reasoning_controller, causal_engine, complete_system_evaluation.
Useful commands: smoke run `python -m rhan.orchestration.cli train --config configs/integrated/smoke_cpu.yaml --run-dir runs/smoke`; examples `python examples/<name>.py --run-dir runs/smoke`; tests `PYTHONPATH=tests:. python3 -m pytest tests -o addopts=""` (the default addopts hides the summary).

## Log
- 2026-11-23 00:50 Cairo: workspace created.
- 2026-11-23 ~04:00: W3 core + invariants (27 tests) green.
- 2026-11-23 ~08:30: training infra + resume tests green (10 tests incl. bitwise pause/resume equality and 2-proc gloo DDP).
- 2026-11-23 ~14:50: storage/encoder/feature-store/dataset tests green; full non-slow suite passes. Synthetic generator re-tuned (CLS now carries object signal; designed gap vs mask-pooled features, documented in docstring).
- 2026-11-24 ~02:50: Phase 3 DONE+TESTED on synthetic fixtures: perception heads/probe, objects (pooling, masks+oracle guard, mask head, slots, tracker, encoder, states, compare), stats (cluster bootstrap), leakage tests (ledger+integrator refuse oracle-derived evidence). Slot attention finding recorded as D-010 (unsupervised IoU 0.58 mean vs random 0.157; supervised-from-scratch worse). All tests incl. slow pass.
- 2026-11-24 ~05:10: Phase 4 DONE+TESTED (W2: metrics, calibrators, certificate+registry [scopes final-test/development], ensemble, evidential, error predictor, shift, selective risk control, quality, evidence builder; W3: registry-verified calibrated claims in integrator, threshold derivation, Stage1B adapter (ASSUMED schema, B-009), integration pipeline test). Full suite: 142 passed incl. slow.
- 2026-11-25 ~09:00: Phase 5 (W4) DONE+TESTED on simulated data: 24 W4 tests pass (fast+slow). Audit bug found by own test (linear audit passed a confounded dataset) and fixed; honest findings in D-011 (ridge competitive; spread uninformative; model-based EIG rewards confirmation).
- 2026-11-25 ~14:00: Phase 6 (W5) DONE+TESTED on simulated data: 23 W5 tests (20 fast, 3 slow). Trust gate: online evidence only lowers trust. Findings D-012. Full suite re-run started.
- 2026-11-25 ~17:00: Phase 7a (W6) DONE+TESTED (mock models only): 44 W6 tests + 7 invariants. Full suite before W6: 189 passed.
- 2026-11-26 ~08:00: Phase 7b (W7) DONE+TESTED on simulated SCMs: 48 W7 tests + 3 invariants; full suite 291 passed in 345 s. Phase 8 started: gates machinery (G0-G10 specs without numbers, PartitionVault, power) 19 tests green.
- 2026-11-27..30: gates collectors, facade, orchestration S0-S9, runner/manifests, preflight/preaudit/export/evaluate/CLI/benchmark implemented and smoke-verified (snapshots S6, S8, S9wip sent).
- 2026-12-01: found and fixed GPU-path defects that CPU tests cannot see: (a) trained models stayed on cuda:N while all consumers feed CPU arrays/tensors -> `StageTrainer.fit` now returns the plain module on the CPU;
  (b) validation closures held CPU tensors against a GPU model -> `gpu.to_model_device`. Added the single-controller multi-GPU launcher (`rhan/training/spawn.py`: `ddp: spawn`, `ddp_procs`; shard-parallel extraction
  `data.num_gpus`); 15 tests on 2 gloo CPU workers incl. pause/resume equality and bit-identical shards. Invariant test for evidence appends now pins the three negative-control probes by (file, function). Suite: 331 passed before the spawn tests.
- 2026-12-02: 20 YAML configs (smoke + Kaggle T4x2 per subsystem + integrated), 8 scripts, 7 examples (run on a finished smoke run), requirements/, pyproject entry points. Fresh smoke run passes its audit.
- 2026-12-03 … 2026-12-05 (approximate dates): D-022 and D-023 recorded; Kaggle layer (`rhan/kaggle/`: environment check, session budget, hand-over seal/restore, artifact storage) and the top-level `kaggle/` wrappers (not a package, D-023).
- 2026-12-05 … 2026-12-06: 12 notebooks generated by `scripts/make_notebooks.py` (D-026); found and fixed that `restore_previous` never matched a real hand-over state; eight docs written and mechanically checked (D-027); `requirements/tested.txt`.
- 2026-12-07: `scripts/smoke_controller_llm.py` (harness only, D-028); lint cleanup and import-resolution check (D-029); wheel build and install-from-wheel check; all twelve notebooks run in order in a real Jupyter kernel; `scripts/make_manifest.py` + `tests/unit/test_manifest.py`; final full-suite run (result recorded in the final report, not here, because a number written into a file goes stale).
- 2026-12-09..10: first real Kaggle S0-S9 run (10 CO3D classes) analysed; fixes D-030/D-031 (LLM path), D-032 (S4 gain fit identified), D-033 (selective-risk start + conformal risk control), D-034 (calibration under shift; held-out novel categories via `data.ood_categories`). Kaggle Cell 1 now streams 30 training + 8 held-out categories (run name `rhan-kaggle-v2`). Not yet run on real data.
- 2026-12-11: steps 1-5 after the real 30+8 run: degraded-view headroom probe (D-036), mixture operating point + multi-level calibration (D-036), G8 at scale harness + frozen margins (D-037), threshold pre-registration/freeze (D-038). Unit tests for each pass; full suite re-run before V1.1 tarball.
- 2026-12-11 (later): V1.2. First real V1.1 run crashed in S0 (degraded store read under the clean name, D-039); fixed and tested. Headroom probe on real CO3D (30 classes, 24 seq/class, 8 views): single/fused-4 accuracy clean 0.904/0.927, mild 0.825/0.873, medium 0.725/0.798, strong 0.611/0.712; the pre-registered rule chose "medium".
- 2026-12-11 (V1.2 check): all ten stages S0-S9 ran to DONE once on the generated-PNG route with degradation active (random-projection encoder, plumbing only, no scientific weight). It is a one-off check, not a standing test.
- 2026-12-12: V1.3. G8 redesigned (spend criterion, positive control, power analysis, criteria in the summary; D-040), prereg files v2, `--also` freezing, Cell 1 v4 (seed 29, 120 sequences/category, thresholds frozen before S1; D-041). Unit/pipeline tests pass; no new real run yet. The replication run `rhan-kaggle-v4-medium-s29` is the next evidence step.
- 2026-12-14: V1.4. S8/G8 prints a progress line every 10 episodes (D-042); no scientific change.
