# WP10 - Lifelong refinement protocol (D-200..209) - DESIGN-FIRST

Read first: `00_MASTER_BRIEF.md`; `rhan/reliability/` (calibration, shift detection), `rhan/orchestration/{runner,context,prereg}.py` (run identity, resume, freezing), `rhan/core/config.py`; D-0xx entries on run identity and the sealed TEST.

## Goal
RHAN improves after deployment WITHOUT breaking the scientific guarantees: a refinement never edits a sealed run; it creates a NEW child run with a parent link, refits only what the protocol allows, and is promoted only if it is not worse than the
parent on a frozen reference set.

## Principles (fixed; the design note must implement them, not renegotiate them)
- New data arrives into a `RefinementBatch` with provenance and a rights tag (research-only vs cleared). It is split into new TRAIN/CALIB/DEV by the existing split machinery; the original sealed TEST is never touched or enlarged.
- Allowed refits: calibrators, open-set reference sets/thresholds (via the existing leave-class-out procedure), class-conditional statistics, optionally the heads (with a configurable switch, OFF by default).
- Every child run records `parent_run_identity`, the data hashes, and a diff of what changed. Run identity of the parent is unchanged.
- Drift monitors (feature-statistics shift, confidence-histogram shift; reuse `fit_shift_detector`) produce a report that RECOMMENDS refinement; they never trigger it.
- Promotion rule: a child is promoted only if a paired non-inferiority check on the frozen reference set passes with margins taken from a prereg FILE (the margins are written by Claude; you take them as an input and implement the test with
  the existing paired bootstrap). Promotion writes a control-plane note (not evidence) to the audit log; rollback to the parent is one command.
- Nothing learned from a refinement ever flows back into a frozen prereg or a gate result of the parent.

## DESIGN-FIRST checkpoint
`docs/dev/designs/WP10_design.md`: data model (`RefinementBatch`, `ChildRun`, `PromotionDecision`), directory layout of child runs, CLI sketch (`rhan refine plan|run|promote|rollback`), what exactly is refit and where the existing code is reused, failure modes (partial runs,
two refinements in parallel, rights tags mixing: a child inherits the MOST restricted tag of its inputs), tests. STOP for "design approved".

## Tests (after approval; write first)
Parent run bytes unchanged after a refinement (hash before/after); child records parent link; sealed TEST indices never appear in any refit input (leakage test with a tripwire); rights tag inheritance; promotion denied when the reference-set check
fails; rollback restores the parent pointer; resume of an interrupted refinement; determinism; default identity hash unchanged.

## Out of scope
Online/continual training of the heads, automatic scheduling, any change to gates or thresholds.
