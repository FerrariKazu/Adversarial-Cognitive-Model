# 10 — Training

## Runner
`rhan/orchestration` runner: stages S0–S9. Each stage is a function of StageContext; reads earlier
outputs, writes files into its own directory, returns a manifest. Runner decides skip/resume/run.

## Identity and resumption
Run identity = hash of resolved config with runtime-only fields removed (D-025). Stage skipped when
manifest DONE and input digests match; resumed from last checkpoint when PAUSED; stale when upstream
digest changed. Training resumable at optimizer-step granularity; data order a function of
(seed, epoch, batch index). Bit-exact on CPU (tested).

## Multi-GPU / Kaggle
Runner stays one process. Workers via spawn (ddp) for spawnable trainers, shard-parallel extraction
with data.num_gpus. Session stop via stop file; failed worker raises SpawnError (D-024). Kaggle:
session output sealed into SHA-256 state file, restored/verified next session.

## Commands
preflight, audit-data, extract-features, train/resume, status, validate, evaluate, export,
verify-artifacts, blockers. Exit codes: 0 done, 1 failed, 2 blocked/invalid, 75 paused, 130 interrupted.
