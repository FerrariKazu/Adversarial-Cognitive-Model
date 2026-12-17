# BLOCKERS (open items that need the user, data rights, or hardware)

| id | blocker | needed from | affects |
|----|---------|-------------|---------|
| B-001 | Stage 0B closeout, Stage 1 design/feasibility/dataset-gate, Stage 1A.3/1A.4 and Stage 1B interface documents are not on any remote branch visible to the sandbox (rhan-exp HEAD d610dd4 has only the Stage 0A package) | user: paste or attach the Stage 1B semantic multi-view interface spec and the CO3D constraints note | W3 interface compatibility (see rhan/evidence/stage1b_compat.py: an adapter written from the task text only) |
| B-002 | No GPU in the build sandbox: GPU code paths (AMP fp16, DDP over NCCL, per-GPU memory monitor, gradient checkpointing on CUDA) are implemented but only CPU/gloo-tested | first Kaggle run: notebook 00 executes the GPU smoke tests | TRAINING-READY claims for GPU |
| B-003 | Real CO3D v2 layout was implemented from the public README/data_types description, never run against a real download | user attaches CO3D subset; notebook 01 audit | G0 |
| B-004 | CO3D dataset-specific terms (LICENSE text) not read; only the codebase licence (CC BY-NC 4.0) was confirmed | user reads dataset LICENSE | derived-artifact uploads |
| B-005 | DINOv2 weights SHA-256 pin: HF repo commit pinned (timm/vit_base_patch14_dinov2.lvd142m @ 4685c99dabffe5affac90bd99dbffd25801ae58d, apache-2.0); the file SHA-256 could not be fetched from the sandbox | first run records it; compare with Stage 0A manifest backbone_weights_sha256 | W0 provenance |
| B-006 | Action-labelled real-world data for W4-Action is not selected/licensed; only the built-in simulator is trainable | user decision (see docs/data_guides) | G6-action, G9 on real data |

## B-007 DINOv3 licence / dataset overlap (open)
DINOv3 weights are distributed under a separate licence and were trained on data whose overlap with CO3D/ImageNet-derived
evaluation sets has not been audited. The `dinov3` adapter slot exists but refuses to load without `license_acknowledged=True`
AND still raises NotImplementedError (no loader is shipped). W0 stays on pinned DINOv2 ViT-B/14. Needed from the user:
licence acceptance decision + overlap audit before this is enabled.

## B-008 V-JEPA 2.1 weights licence / compute (open)
Same treatment as B-007 for video-JEPA encoders: slot exists, loader intentionally not shipped. W4 uses a compact trainable
predictor over frozen DINOv2 features instead, so nothing in v1 depends on this.

## B-009 Stage 1B conformance (open, consequence of B-001)
`rhan/evidence/stage1b_compat.py` implements an ASSUMED schema (`assumed-v0`). No Stage 1B fixtures were available, so
there is no conformance test. Compatibility is therefore NOT claimed. Needed: the Stage 1B view-output / decision schema.

## B-010 Small open reasoning model not exercised (W6)
`HFCausalLMAdapter` (transformers, greedy, pinned revision) has never loaded real weights here: this workspace has no `transformers` and no model download was approved/possible. Candidate small open models and licences must be chosen and
their licence checked by the user before use. The harness for trying one exists: `scripts/smoke_controller_llm.py` (its `--selftest` mode, with a scripted stand-in model, is tested; it has never been run against real weights, so this blocker stays open). Required before any claim about a model-driven controller: run it with a pinned model on Kaggle (internet on), record `fingerprint()`, then pass `noninferiority_gate` on DEV with preregistered margins.
The vision-language path (images into the model) is not implemented.

Update 2026-12-09 (see D-030): a first run on Kaggle (Granite 4.2 3B) gave 0 usable proposals out of 10. The adapter then had no chat template and kept no record of rejected replies; both are fixed in the code, and the smoke report now says why each fallback happened. Second run (chat template applied): the model answered with prose reasoning and ran out of its 160 tokens before any JSON (D-031: the reply is now started with a JSON prefix). Not re-run since; the blocker stays open.

Update 2026-12-11 (see D-037): `scripts/g8_at_scale.py` compares several small models on the same S8 episodes against pre-registered margins (`configs/prereg/g8_margins_v1.json`). It has been run only with scripted stand-ins; no real-model comparison exists yet, so this blocker stays open.

Update 2026-12-12 (B-010, see D-040): the G8 harness now has a spend criterion, positive control and power check; the v3-medium result (NOT_SHOWN for both small models, about twice the planner's spend) came from a gate that could not have passed at n=100. Still open: no real controller has passed a gate that could pass.

## B-011 W7 is exercised only on SIMULATED closed-space SCMs (open)
No real-system executor exists by design (`RealWorldExecutor` is a stub that raises). Before any claim about a real system: the user must choose the target system and approve a safety/ethics review, supply an executor implementing `ExecutorInterface`, enumerate the hypothesis space and prior with domain experts, and preregister the conclusion thresholds (`ConclusionRule` defaults are UNVALIDATED conventions). The out-of-space guard is conditional on the realised design (approximate under adaptive design).

Update 2026-12-10: third run gave fallback rate 0.0 (valid proposals), so the format problem is closed; whether the model's proposals are GOOD is decided only by G8 with preregistered margins, still not run. The blocker stays open.

## V2 items not built or not exercised (informational, not a numbered blocker)
- Not built in V2.0: AnyUp upsampling (S11), looped world model / latent-planning baseline / play data (S12), encoder bench and own minimal JEPA (S13), thermal and scalar-sensor input adapters, dynamic scenes, lifelong refinement, hardening pass, pip library, remote (NVIDIA NIM) controller adapter, Colab+Hugging Face runner. Each needs real weights or hardware that this workspace lacks, or is sequenced after the Kaggle results are reviewed.
- Not exercised: any real-weight model (LoopMap, AnyUp, DINOv3, small language models), a GPU, an RTX 4060 frame rate for the viewer.
- G11 thresholds are proposed, not approved. G6, G9 and G10 cannot pass in this build regardless of numbers (B-006, B-011, B-001/B-009).
