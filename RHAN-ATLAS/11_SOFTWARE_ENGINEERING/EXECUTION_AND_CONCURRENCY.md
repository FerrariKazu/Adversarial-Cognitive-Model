# Execution and Concurrency

**Status:** IMPLEMENTATION DETAIL · **Version:** 1.0

## Pipeline

- Encoder runs in a worker process/thread pool; the filter runs in the main
  inference process.
- Observations are immutable; the encoder receives copies.
- Particle updates are single-writer; parallelism is across particles or across
  independent episodes, never within one particle's state.
- The audit log is append-only with a single writer; readers use snapshots.

## Async boundaries

`encode` may be async/batched. `filter.step` is synchronous and deterministic given
its inputs. `audit.append` is synchronous before a decision is released.

## Device management

- `device=cpu` is the reference; `cuda` must produce the same results within
  documented tolerances.
- Determinism: fixed seeds, deterministic algorithms where available, no
  nondeterministic reduction for the reference tests.
- GPU OOM is a `BudgetExceeded`, not a silent fallback to a smaller model.

## Resource monitoring

Record wall time, CPU/GPU memory, particle count, ESS, assignment count, and
checkpoint size per epoch. No performance guarantee is claimed until measured.
