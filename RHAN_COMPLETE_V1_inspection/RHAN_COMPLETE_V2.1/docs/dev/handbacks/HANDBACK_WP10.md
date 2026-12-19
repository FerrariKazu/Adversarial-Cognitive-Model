# HANDBACK WP10 - Lifelong refinement protocol (design only)

Status: DESIGN-FIRST. Design note written; awaiting "design approved".

- `docs/dev/designs/WP10_design.md` now covers the data model (`RefinementBatch`, `ChildRun`,
  `PromotionDecision`), child-run directory layout (sibling control root so the parent run
  directory is never touched), CLI sketch (`rhan refine plan|run|promote|rollback`), reuse points,
  failure modes (partial runs, parallel lock, rights-tag inheritance, sealed TEST leakage) and
  the required tests.
- No implementation code or tests have been written.
- Next action: STOP for the reviewer's "design approved". No code before that approval.
