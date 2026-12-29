# RHAN coding-agent master brief (read this first, every time)

You are the implementation agent. The planner/reviewer is Claude (Sonnet 5.5). You build; Claude reviews every commit before it counts.
The owner (Kazu) decides priorities. If anything here conflicts with an instruction you receive elsewhere, STOP and ask.

## 0. Project in six lines
RHAN = Recurrent Hierarchical Attention Network: frozen DINOv2 ViT-B/14 -> object slots -> calibrated per-view logits -> hash-chained Evidence Ledger (OBSERVED evidence only)
-> belief + decision (ACCEPT / RETAIN / REVISE / REQUEST_EVIDENCE / ABSTAIN) -> active perception (planner + latent world model; an optional LLM only PROPOSES typed JSON, a validator
checks it, a deterministic planner is the fallback) -> replay + 3D viewer + explanation layer. Scope: DEVELOPMENT ONLY. No gate has passed, the sealed TEST partition has never been
opened. Dataset so far: CO3D. Target application: autonomous industrial inspection (Real-IAD is the chosen industrial dataset). Demo hardware: RTX 4060 laptop (8 GB). Training: Kaggle.

## 1. Where things are
- Repo: `Adversarial-Cognitive-Model`, branch `rhan-exp` (we all work on this ONE branch; do not create other branches, do not touch `main`).
- Library root (call it `$LIB`): `RHAN_COMPLETE_V1_inspection/RHAN_COMPLETE_V1/` (the name is historical; it holds V2.0 + G10 commit 38002fe). All paths below are relative to `$LIB`.
- The working tree also contains the OWNER'S uncommitted edits elsewhere (e.g. `rhan_atlas/`, `audit/`, `scripts/`, `tests/` at repo root). NEVER run `git add -A`, `git add .`, `git commit -a`,
  `git stash`, `git checkout -- .`, `git reset --hard` or `git clean`. Stage ONLY the exact paths you created or changed under `$LIB`.
- Code: `rhan/` (~22k lines). Stage pattern: `rhan/orchestration/stage_*.py` (`run_sN(ctx: StageContext) -> StageOutcome`), config dataclass in a NEW `rhan/orchestration/cfg_<name>.py`
  (subclass `BaseConfig`, see `cfg_openset.py`), registry/gates wired by Claude from your INTEGRATION file. Docs: `docs/ARCHITECTURE.md`, `docs/SCIENTIFIC_GATES.md`,
  `IMPLEMENTATION_DECISIONS.md` (D-0xx), `BLOCKERS.md`, `PROGRESS.md`. Existing reference modules: `rhan/replay/geometry.py` (GeometryBackend Protocol), `rhan/explain/report.py`,
  `rhan/controller/adapter.py` + `models.py` (LLM adapters), `rhan/api/pipeline.py` (Session), `rhan/reliability/openset.py` (open-set), `rhan/colab/` (Colab/Kaggle/HF sync).
- Tests: `python3 -m pytest <path> -q -p no:cacheprovider` from `$LIB`. Known unrelated failures: spawn tests that need more than one CUDA device. Everything else must stay green.
- Machine: Windows 11 + WSL2 Ubuntu 22.04, Python 3.10, torch 2.9.1+cu128, RTX 4060 (8 GB; other apps use ~1.8 GB), ~8 GB RAM visible in WSL (swap is full: do not load more than ~3 GB at once).
  Real weights MAY be used on this machine, but never commit weights, datasets, runs or caches.

## 2. Hard rules (a violation is a defect and the commit is rejected)
1. **Tests first.** Write the tests listed in your work package BEFORE the implementation, run them (they must fail for the right reason), then implement. Never weaken, delete or skip an
   existing test to make something pass. If you believe an existing test is wrong, stop and write it up in your handback; do not edit it.
2. **No new scientific thresholds.** Operating defaults are fine. A pass/fail number for a gate is written by Claude in a prereg file; you expose metrics and invariants, you do not decide.
3. **Backwards compatible and OFF by default.** New behaviour lives in new files or behind new config fields whose defaults reproduce current behaviour exactly. The default run identity
   hash (`RunConfig.identity_hash`, currently `11b15c29bc4016d4`) must not change.
4. **Provenance.** Predicted / inferred / generated content (LLM text, generated geometry, upsampled features) NEVER enters the Evidence Ledger as evidence. LLM output is a proposal or a
   presentation, never evidence. Generated geometry is always a separate layer labelled with its provenance (`rhan/core/provenance.py`).
5. **Fail closed, typed errors.** Use `rhan/core/errors.py` classes (add subclasses in your own module; do not edit errors.py). Missing optional dependency -> `DependencyUnavailable` with an
   actionable message. A stage that cannot run -> `StageStatus.BLOCKED` with a reason. NEVER silently fall back to a different model/backend: a fallback must be explicit, logged and labelled.
6. **Secrets.** `HF_TOKEN`, `KAGGLE_*`, `NVIDIA_API_KEY` are read from the environment only; never printed, logged, written to files, put in exceptions or hard-coded. Add a test with a sentinel value.
7. **No proprietary APIs inside `rhan/`** (an invariant test greps imports). Open-weights models only, behind adapters, pinned to a full 40-character commit revision. `trust_remote_code=True`
   is forbidden unless a registry entry opts in explicitly AND the revision is pinned.
8. **Cross-platform.** Linux/WSL2 and Windows 11: `pathlib`, `encoding="utf-8"`, atomic writes via `rhan.core.hashing.atomic_write_text`, no `fcntl`, no `os.fork`, no shelling out, no hard-coded `/`.
9. **Determinism.** Seeded RNG only (`rhan/core/seed.py`); no wall-clock inside anything that is hashed.
10. **Honest prose.** Docstrings/docs say what was measured and what was assumed. The words "validated", "state of the art", "production-ready" do not appear. Code paths that need real weights
    and were not run say so in the docstring ("NOT exercised against real weights").
11. **Licences.** Do not add a dependency, model, dataset or vendored file without recording its licence and exact version/revision in your handback. Do not change the repository licence. Do not
    publish anything (PyPI, GitHub Releases, HF uploads). Do not upload any derived data to Hugging Face.

## 3. Files you may not edit (Claude integrates these)
`rhan/orchestration/registry.py`, `context.py`, `configs.py`, `cli.py`, `rhan/evaluation/gates.py`, `collectors.py`, `rhan/__init__.py`, `docs/SCIENTIFIC_GATES.md`, `IMPLEMENTATION_DECISIONS.md`,
`BLOCKERS.md`, `PROGRESS.md`, `IMPLEMENTATION_MANIFEST.md`, `MANIFEST.sha256`, anything under `configs/prereg/`, anything under `rhan/evidence/` and `rhan/ledger/`, existing tests.
Exception: a one-line fix of an obvious bug in another non-listed file, listed in your handback with the failing test that proves it.
For anything needing those files write `docs/dev/integration/INTEGRATION_WPxx.md`: exact registry lines, config class + module, metric names with direction, docs text, decision-log text in YOUR
D-number range, blocker text.

## 4. Workflow per work package
1. Read the whole package file and the code you will touch. For packages marked DESIGN-FIRST, commit `docs/dev/designs/WPxx_design.md` (what, interfaces, tests, risks, open questions) and STOP until
   Claude replies "design approved". Do not start coding before that.
2. Write tests first (rule 1). 3. Implement in small commits. Commit message: `WPxx: <what>`; stage explicit paths only; do not push until the work package is done and tests are green.
4. Before the handback run: the full unit + integration suite, and `python3 scripts/make_manifest.py --check` (if you added files run `python3 scripts/make_manifest.py` and commit the regenerated manifest
   as a SEPARATE commit `WPxx: regenerate manifest`).
5. Write `docs/dev/handbacks/HANDBACK_WPxx.md` (under 700 words): commit hashes; files added/changed; public API (name + one line each); config fields + defaults; tests added and the EXACT command output
   summary (passed/failed counts); what was NOT exercised (weights/GPU/network); licences and revisions of anything new; known limitations; open questions. Report failures honestly.
6. Push `rhan-exp` and tell the owner "WPxx ready for review". Claude reviews the diff, runs the suite, and replies "accepted" or a numbered list of changes. Only then start the next package.

## 5. D-number ranges for decision-log text
WP01 D-110..119, WP02 D-120..129, WP03 D-130..139, WP04 D-140..149, WP05 D-150..159, WP06 D-160..169, WP08 D-180..189, WP09 D-190..199, WP10 D-200..209.

## 6. Stop-and-ask conditions
Anything that would: change a gate, a threshold, the ledger, a split, or the sealed TEST handling; need a licence decision; need more than ~3 GB RAM or ~6 GB VRAM; download more than 5 GB; touch files
outside `$LIB`; require a network call in a unit test; or that you do not understand. Ask, do not guess.
