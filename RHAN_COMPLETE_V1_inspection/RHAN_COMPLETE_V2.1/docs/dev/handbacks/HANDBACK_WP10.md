# HANDBACK WP10 - Lifelong refinement protocol (design only)

Status: APPROVED with changes (review round 4, 2026-12-19). No implementation code or tests yet.

- `docs/dev/designs/WP10_design.md` updated with all 7 required changes and the four answers:
  - reference set = parent DEV (no-regression) plus new-batch DEV (adaptation), both from the frozen margins file;
  - `pool_parent` switch (default true) pools the parent's non-sealed CALIB rows;
  - `RHANSystem.from_run(...)` loads the parent unless `use_refinement=True`;
  - stale-lock rule and `rhan refine unlock --force`;
  - promoted child is `UNVALIDATED`, no inherited certificate or gate result;
  - CLI parser in `rhan/refinement/cli.py` (`main(argv)`, `register(subparsers)`);
  - three extra tests (margins changed; no parent prereg/gate writes; crash between pointer write and audit append).
- Rights tags stay two (`cleared`, `research_only`); unknown becomes `research_only`; the dataset licence id is recorded in `RUN.json`.
- Optional head refit stays OFF by default; when ON it touches only existing heads with existing trainers and records refit artifact hashes.
- Control root stays the sibling `<parent>.refinements/`.
- Next action: implement tests first, then code, after the remaining review items (AnyUp fetch, checker class fix) land. No code before tests.