# G4 — P3-SYS Production Integration Specification

**Project:** RHAN-ATLAS
**Workstream:** G4 recovery / production adoption
**Date:** 2026-12-04
**Status:** Design (no production code changed)

## 1. Objective

Integrate the validated P3-SYS candidate (enumeration + systematic resampling,
ADR-017 Option A, 512 particles, UKF-conditioned states) into the production
`BeliefFilter` path in a reversible manner, preserving all invariants.

## 2. Current production path

`rhan_atlas/belief/filter.py::BeliefFilter._apply_assignment` (per particle,
per epoch):
1. Build assignment problem from active entities and detections.
2. `enumerate_assignments(problem, assignment_cap=config.assignment_cap, ...)`.
3. Evaluate joint mass for each retained assignment; sample one; apply.
4. Status `INCOMPLETE` if `result.complete` is false.

P3-SYS differs: it enumerates the **joint two-epoch** assignment space
(`enumerate_joint` in `p3_block.py`) and samples particles from the joint
posterior, rather than per-epoch independent assignment.

## 3. Integration design

### 3.1 New component: `P3SysAssignmentEngine`

- Location (proposed): `rhan_atlas/belief/p3_sys_engine.py` (new module; no
  existing file modified until adoption).
- Inputs: initial entities, observations (1 or 2 epochs), model, n_particles,
  seed, assignment_cap.
- Outputs: particle list (discrete histories + continuous states), logZ,
  completeness flag, status.
- Reuses: `enumerate_assignments`, `exact_posterior` (for diagnostics only),
  UKF predict/update, `EpochDiscrete`.

### 3.2 BeliefFilter changes (proposed, reversible)

- Add config flag `use_p3_sys: bool = False` (default False → current path).
- When True, `step()` delegates to `P3SysAssignmentEngine` for the assignment
  stage instead of per-particle `_apply_assignment`.
- Retain `_apply_assignment` as the reference path for A/B comparison.
- Status mapping: P3 joint incomplete → `INCOMPLETE` with reason
  `ASSIGNMENT_TAIL` (same as production), not a crash. logZ reported in
  metadata.

### 3.3 Preserved invariants

- ADR-017 Option A (assignment-first, then factor application).
- 512-particle budget (`particles_parent/retained/candidate = 512`).
- UKF-conditioned continuous states (predict/update unchanged).
- Entity identity and state-history alignment (births tracked per epoch).
- Evidence provenance (factor_ids, observation_ids unchanged).
- Audit/replay (deterministic given seed + config).
- Failure/abstention behavior (incomplete → status INCOMPLETE, not silent).

### 3.4 Determinism

- Systematic resampling with frozen `mass_desc` ordering and canonical tie-break.
- Seed threaded through config; no global RNG.
- Enumeration cache keyed by (entities, detections, masses) — preserved.

## 4. Rollback strategy

- Feature flag `use_p3_sys` defaults False; reverting is a config change.
- Reference path (`_apply_assignment`) retained and tested.
- No schema or checkpoint format changes; particles remain interchangeable.
- Rollback validated by existing `test_rhan_atlas_g4_regression` and
  `test_rhan_atlas_wave2_assignment`.

## 5. Regression-test plan

- Cap 64/256/512 completeness and overflow (existing + new).
- Exact reference consistency (KL vs exact_posterior at matching cap).
- Deterministic systematic ordering (ordering hash stability).
- Particle-state alignment (continuous state per particle matches its assignment).
- Entity identity preservation (births/deaths consistent across epochs).
- Birth/death history consistency (EpochDiscrete fields).
- BeliefSnapshot consistency (status, ess, unique histories).
- Audit/provenance consistency (factor_ids, observation_ids).
- Replay determinism (same seed → identical particles).
- Production fallback (incomplete → INCOMPLETE status, no crash).
- Runtime/memory limits (worst-case n=3,m=4 under 0.1s, no RSS regression).

## 6. Performance-test plan

- Per-case enumeration time at cap 256 and 512 on canonical population.
- Peak RSS during 512-particle joint run.
- Worst-case (n=3,m=4, 304 assignments) enumeration < 0.05s.
- No regression vs current filter on T=2 (all complete).

## 7. Proposed ADR / config changes

- If cap 256 adopted: update `RuntimeConfig.assignment_cap` default 64→256 and
  `assignment_work_cap`/`search_node_cap`/`search_work_cap` accordingly, plus
  `verify_particle_budgets.py` (currently asserts 64). Requires new ADR
  (e.g., ADR-021) and test updates.
- If cap 64 retained: no config change; P3-SYS runs truncated on 23.7% of
  high-detection T=1 cases (status INCOMPLETE). Document as accepted limitation.
- Recommendation in separate report.

## 8. Files to create/modify (proposed)

Create:
- `rhan_atlas/belief/p3_sys_engine.py`
- `tests/test_p3_sys_integration.py`

Modify (only if adoption approved):
- `rhan_atlas/belief/filter.py` (feature flag + delegation)
- `rhan_atlas/config/runtime.py` (cap default, if 256)
- `RHAN-ATLAS/14_VALIDATION/harness/verify_particle_budgets.py` (if cap changes)

No changes until adoption decision.
EOF