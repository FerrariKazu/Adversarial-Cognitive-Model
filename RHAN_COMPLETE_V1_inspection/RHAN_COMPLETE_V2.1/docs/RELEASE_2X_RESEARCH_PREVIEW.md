# Release 2.2.0 — 2.x research-preview candidate (corrected local build)

Status: **corrected candidate prepared locally on 2026-12-24. Not pushed, not tagged on a remote, not published to PyPI or Zenodo.** Decision records: D-063, D-064 and D-066 in [`../IMPLEMENTATION_DECISIONS.md`](../IMPLEMENTATION_DECISIONS.md).

## What this candidate is

A research-preview release of RHAN COMPLETE v2 that makes four facts clear before anything else:

1. The implementation is code-complete for its documented scope.
2. It has been tested using CPU execution and synthetic fixtures.
3. It has not been trained or scientifically evaluated on real data.
4. No scientific gate has passed (a working gate implementation is not a passed scientific gate).

Capability status is split into functional, experimental and blocked items in [`../README.md`](../README.md).

## Publication history (factual, not a claim of completion)

- 2026-12-23: a clean repository built from the then-current 480-file `MANIFEST.sha256` was pushed publicly to GitHub as `FerrariKazu/rhan-complete`, commit `88b18eb1026f1ae0772f31c1c99d254bf6c679d3`, annotated tag `v2.2.0`. No GitHub Release was created.
- That push was made before owner and rights-holder licence confirmation, and before a publication content audit. It is an **incomplete publication**: it includes internal development files and one third-party-derived test sample, and the licence is not confirmed.
- 2026-12-24: a path-by-path audit of the manifest was run. The corrected candidate excludes 71 files and adds 2 new files, for 411 manifest files. This corrected candidate exists **locally only**; nothing was pushed, tagged remotely, released or uploaded.
- Removing a file from a later commit does not remove it from the public Git history of `88b18eb`. A corrected public history needs a decision from the owner (and, if the history must be rewritten, a force-push or a new repository).

## Licence and venue decisions

| Decision | Choice |
|---|---|
| Code licence | **Apache-2.0 proposed** (`LICENSE`); explicit patent grant; reuse and extension friendly. Specified in the owner's brief. **Owner and relevant rights-holder (research group, university, collaborators) confirmation is outstanding; the licence is not legally confirmed** (D-063) |
| Datasets and weights | **not bundled, not downloaded, not uploaded**; each keeps its own terms and the upload policy withholds unreviewed derived artifacts |
| Public source today | `FerrariKazu/rhan-complete` (commit `88b18eb`, tag `v2.2.0`); incomplete, see above |
| GitHub Release | **none created** |
| PyPI | **none**; defer until packaging and API work are complete |
| Zenodo | **none**; archive a later approved tagged release for a DOI |
| Upload or remote action in the correction step | **none** |

Compatibility notes: the DINOv2 ViT-B/14 checkpoint was recorded as Apache-2.0 when pinned (`timm/vit_base_patch14_dinov2.lvd142m`), but its file SHA-256 still has to be recorded on the first real extraction (B-005) and checked against the exact weights used. Third-party items keep their recorded status in [`LICENSE_AND_DATA_RIGHTS.md`](LICENSE_AND_DATA_RIGHTS.md). Dataset terms for CO3D (B-004), Super-CLEVR, MOVi-C, CLEVRTex and Real-IAD remain unreviewed.

## Publication content audit and allowlist

`scripts/make_manifest.py` now skips the excluded paths, so `MANIFEST.sha256` lists only the approved allowlist.

Excluded by default (71 files in the current tree):

| Path | Classification | Reason |
|---|---|---|
| `scratchpad/` (3 files) | INTERNAL | Scratch scripts with local absolute paths |
| `results5_report.md` | INTERNAL | Historical local results dump with local absolute paths and a username |
| `WP_BRIEF/` (11 files) | INTERNAL | Work-package briefs and internal instructions |
| `docs_atlas/` (21 files) | INTERNAL | Historical project documentation |
| `docs/dev/` (31 files) | INTERNAL | Work-package designs, handbacks and integration notes (development notes) |
| `PROGRESS.md` | INTERNAL | Historical build log with local workspace paths |
| `0001_g8_enforced_stop_and_resume.patch` | INTERNAL | Local development patch file |
| `build_v2_2_tarball.py` | INTERNAL | Local build helper with a local absolute path |
| `tests/fixtures/controller_audit_granite_v1_sample.jsonl` | RESTRICTED | Audit sample from a run on a dataset whose terms are unreviewed; the test now builds its own rows |

The full path-by-path audit (481 files in the working manifest before this change, plus the new test file) is in the handback record outside this repository. No file is excluded on the basis of ownership alone; the remaining 411 files were classified `PUBLIC_RELEASE`. Two changes were made during the audit: a hard-coded local path default was removed from `scripts/g7_latent_planner_arm.py`, and a test that read a leftover `/tmp` file now builds its own payload.

## What is in the candidate

- The `rhan` package (2.2.0), configs, 12 notebooks, Kaggle wrappers, examples, tests, scripts and public docs, all listed in `MANIFEST.sha256`.
- Draft G12 infrastructure: `rhan/compositional/` and `scripts/g12_harness.py` with unit tests; fixture-only, off by default, no threshold frozen.
- Documents: `docs/G12_SPEC.md`, `docs/G1_THRESHOLD_SPEC.md`, `docs/G7_LIMITATION_REPORT.md`, `docs/G11_LIMITATION_REPORT.md`, `docs/CONFIRMATORY_RUN_SPEC.md`.
- `CHANGELOG.md` and the rewritten `README.md`.
- Existing gate outcomes are unchanged: G7 and G11 ship as documented limitations; no threshold was changed and no development episode was retuned.

## What is not in the candidate

- No trained weights, no real-data results, no passed gate, no frozen gate thresholds.
- No implementation of G12 on real datasets, no pilot/freeze, no sealed look, no unfamiliar-object demonstration, no concept memory, no novelty-detector redesign.
- No GitHub Release, no PyPI package and no Zenodo record.
- No internal notes, work-package briefs, scratch material, historical build logs or third-party-derived audit sample.

## Protected-file edits in this candidate

- `rhan/evaluation/gates.py`: adds only the G12 draft template, with `threshold = None`, no sealed-test evaluator and the criterion and invariants listed in [`G12_SPEC.md`](G12_SPEC.md). The reviewer accepted this edit. No existing gate spec or threshold changed.
- `rhan/refinement/batch.py` + `rhan/refinement/types.py`: the batch identity now records an explicit scheme. `batch-identity/2` excludes the wall-clock `created` field from the identity and content hashes, so the same batch spec gives the same id at different times. Legacy `batch-identity/1` artifacts (with `created` included) and untagged artifacts from the 88b18eb push remain readable and verifiable through `verify_batch`; their recorded batch ids are kept, never rewritten or silently reinterpreted. A batch that declares a scheme is checked only against that scheme. No existing batch file or result was changed. Tests: `tests/unit/test_batch_identity.py` and `tests/synthetic/test_w10_refine.py`.

## Clean-install verification procedure

The candidate is checked from a built wheel in a fresh virtual environment that does not contain the source tree on `sys.path`:

1. Build the wheel and source distribution from the clean candidate tree.
2. Run `scripts/check_wheel_clean.py` on both artifacts (no forbidden weights, caches, results or secrets; expected package resources present).
3. Install the wheel with its dependencies satisfied into a fresh environment.
4. Run the smoke profile from another directory; check `status`, `validate` (all reports must have `counts_as_evidence = false`), and a session/public-API example.
5. Verify the recorded ledger hash chain and the run directory audit.

The build check for this candidate was run locally; its result (artifact names and SHA-256) is in the final handback of the correction session and is not written into this file because editing the file changes the manifest hash it is listed under.

## Public release from a clean repository (not done in this correction step)

Do not push the working repository: it also holds unpublished experiments and audit material outside the manifest. Do not push the existing public repository history as a correction: `88b18eb` still contains the excluded files. When the owner has confirmed the licence with the research group, the university and collaborators, and has decided how to handle the existing public repository:

1. Create a new empty directory and copy into it only the files listed in `MANIFEST.sha256`, plus `MANIFEST.sha256` itself.
2. Run `sha256sum -c MANIFEST.sha256` in the new directory; every entry must be `OK` and no extra files must exist.
3. Run `git init -b main`, add the listed files, and make one initial commit.
4. Decide with the owner whether to replace the existing repository history (force-push or new repository) and re-tag; then push that commit and tag `v2.2.0` or a new agreed tag from the new directory.
5. Upload the wheel and source distribution from `dist/` as release assets only after the checks in the clean-install procedure pass on the tagged tree.

If the existing public repository must be made private or removed while this is unresolved, that is an owner action on GitHub.

## Suggested release text (when the owner publishes)

> RHAN COMPLETE v2.2 — research preview. Modular multi-view visual-intelligence research system: frozen encoder, object-centric representation, evidence ledger, belief revision, predictive world model, active perception, guarded controller and causal experiment engine. Code-complete for its documented scope; tested on CPU and synthetic fixtures; not trained and not scientifically evaluated on real data; no scientific gate has passed. Apache-2.0 proposed; licence confirmation outstanding. Datasets and weights are not bundled.
