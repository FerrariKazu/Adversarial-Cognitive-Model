# Changelog — RHAN COMPLETE v2

## 2.2.0 — 2.x research-preview candidate (2026-12-23; corrected local build 2026-12-24)

Status: research preview. Code-complete for its documented scope; tested on CPU and synthetic fixtures; not trained or scientifically evaluated on real data; no scientific gate has passed.

### Publication history and licence status (factual)
- Apache-2.0 is the **proposed** licence (`LICENSE`, `pyproject.toml`). Owner and relevant rights-holder (research group, university, collaborators) confirmation is **outstanding**; the licence is not legally confirmed (D-063).
- 2026-12-23: a clean repository built from the then-current 480-file `MANIFEST.sha256` was pushed publicly to GitHub as `FerrariKazu/rhan-complete`, commit `88b18eb1026f1ae0772f31c1c99d254bf6c679d3`, annotated tag `v2.2.0`. No GitHub Release was created.
- That public push is an incomplete publication: it was made before licence confirmation and before a publication content audit, and it includes excluded internal files. Removing files from a later commit does not remove them from that Git history.
- 2026-12-24 correction (D-066): the candidate was rebuilt locally with an approved allowlist; 71 files are excluded and 2 files are new (411 manifest files). Nothing was pushed, tagged remotely, released or uploaded in the correction step. No GitHub Release, PyPI package or Zenodo record exists.

### Added
- Apache-2.0 `LICENSE` and licence metadata in `pyproject.toml` (proposed licence, not confirmed).
- Research-preview README rewrite with the four status statements and a capability-status section (functional, experimental, unresolved blockers).
- `CHANGELOG.md` and `docs/RELEASE_2X_RESEARCH_PREVIEW.md` (candidate contents, publication history, licence/venue decision, content audit, clean-install check, local artifact).
- Draft G12 gate template (null thresholds) and `rhan/compositional/`: generated fixture, combination-disjoint and scene-disjoint split builder with held-out-combination hash, relation head over learned representations, baselines B0–B4 with equal head size, local Super-CLEVR and MOVi-C adapters (CLEVRTex reserved), and a fixture harness.
- `scripts/g12_harness.py` (off by default; scope smoke; `counts_as_evidence=false`).
- `docs/G12_SPEC.md` (compositional generalization and relational transfer, DRAFT 0.1).
- `docs/G1_THRESHOLD_SPEC.md` (G1 tolerance specification and cache-validity conditions; proposal, not frozen).
- `docs/G7_LIMITATION_REPORT.md` and `docs/G11_LIMITATION_REPORT.md` (documented limitations for the 2.x preview).
- `tests/unit/test_batch_identity.py`: deterministic batch identity, legacy-scheme compatibility and verification tests.
- Unit tests for the G12 draft package.

### Changed
- `default_gate_specs()` adds G12 (draft, no thresholds, no sealed evaluator); smoke-scope `validate` reports G12 as BLOCKED. This is the edit to `rhan/evaluation/gates.py`; the reviewer accepted it. No existing gate spec or threshold changed.
- `rhan/refinement/batch.py` and `rhan/refinement/types.py`: batch identity has an explicit scheme (`batch-identity/2` excludes the wall-clock `created` field from identity and content hashes). `verify_batch` verifies stored batches without rewriting their ids; legacy `batch-identity/1` and untagged artifacts from the 88b18eb push remain readable and verifiable. Batch ids planned before this change differ from scheme-2 ids; no existing batch file or result was changed.
- Handback correction (D-064): the first handback did not list the two protected-file edits above (`rhan/evaluation/gates.py` and `rhan/refinement/batch.py`).
- Publication content audit (D-066): `scripts/make_manifest.py` skips the excluded paths; the excluded set is `scratchpad/`, `WP_BRIEF/`, `docs_atlas/`, `docs/dev/`, `PROGRESS.md`, `results5_report.md`, `0001_g8_enforced_stop_and_resume.patch`, `build_v2_2_tarball.py` and `tests/fixtures/controller_audit_granite_v1_sample.jsonl`.
- `scripts/g7_latent_planner_arm.py`: removed the hard-coded local path default for `--run-dir`; the option is required unless `--from-json` is given. `tests/unit/test_g7_latent_planner_arm.py` now builds its own report payload instead of reading `/tmp`.
- `tests/synthetic/test_controller_v2.py`: the audit-report test builds its own 40-row V1-style audit log instead of reading the third-party-derived sample fixture.
- `UploadPolicy` records `superclevr`, `movic` and `clevrtex` as unreviewed datasets: derived artifact uploads are withheld.
- `scripts/make_results_table.py` lists G0–G12.
- Manifest and documentation checks updated for G12, for the new documents and for the excluded paths.
- Model card, limitations, installation and licence documents updated to match the research-preview status and the proposed Apache-2.0 licence (D-063), including the factual publication history and the MIT-licensed three.js notice.

### Not changed
- No gate threshold was frozen or altered. G7 and G11 verdicts and thresholds are unchanged; no development episode was retuned.
- No scientific claim was added. No real-data training or evaluation was run. No dataset or weights were downloaded, bundled or uploaded.
- No module default changed to ON; G12 remains an opt-in harness.
- The working repository was not pushed. The corrected candidate must come from the files listed in `MANIFEST.sha256`; see `docs/RELEASE_2X_RESEARCH_PREVIEW.md`.

## Earlier builds (summary)
- 2.1.0 (2026-12-17): V2 additions — open-set rejection (S10/G11, thresholds proposed), replay recorder, geometry backends, static viewer, explanation layer; controller prompt v2; round-8 integration-test triage, conservative G7 verdicts, and standalone-script documentation.
- 2.0.0 (2026-12-14): V2 conversation layer, lifelong refinement, looped world model, encoder bench, Real-IAD reader, Kaggle session hardening; V1.4 S8/G8 progress reporting.
- 1.x (2026-11-23 … 2026-12-12): V1 build — W0–W7, pipeline S0–S9, gates G0–G10, 12 notebooks, Kaggle layer, export and verification; first real Kaggle S0–S9 run analysis and gate-threshold pre-registration. Details in `IMPLEMENTATION_DECISIONS.md`.
