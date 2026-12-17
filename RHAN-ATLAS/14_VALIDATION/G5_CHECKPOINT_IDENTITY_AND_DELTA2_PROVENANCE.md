# G5: CANDIDATE CHECKPOINT IDENTITY AND Δ2 PROVENANCE

**Status:** H-7 NOT frozen. H-8 not issued. Holdout sealed and unopened. No Git commits made during this audit.

**Date:** 2026-12-06

## Lead summary table

| Task | Finding | Status |
|---|---|---|
| 1 | Documents conflict: prereg/calibration artifact name `rhan_head_trained.pt` (fb3620e2…); R3c comparator freeze / R3 provenance / R3C training results name `rhan_head_r3c.pt` (file 2d352fe8… / content e9fb5430…). On-disk file hashes verified. | CONFLICT |
| 2 | `g5_eval_expansion.py` loads `rhan_head_r3c.pt` via `CKPT` env default; loading line is the original committed default, not altered by the prototype-loader change. | PASS |
| 3 | Only `rhan_head_trained.pt` reproduces the old TSV RHAN column exactly (max per-seq diff 0.000000). Registered candidate `rhan_head_r3c.pt` does not. | CONFLICT (resolved: old TSV = trained.pt) |
| 4 | Registered candidate (`rhan_head_r3c.pt`) under registered comparator: Δ2 point 0.0996, LCB 0.0550 (deterministic, byte-identical rerun). 20-pilot audit values are for `trained.pt`, not r3c. | B |
| 5 | Provenance table produced (see below). | PASS |
| 6 | Shared loader `rhan_atlas/evaluation/rhan_checkpoint.py` added; 3 confirmatory scripts migrated; test added (4 passed). | PASS |
| 7 | 40 unexposed dev sequences (4/category), all with masks (160 frames); SE ~0.06–0.09 for 4 seq/category; compute estimate from R3c record. | PASS |

**Outcome chosen: B.** The registered candidate (`rhan_head_r3c.pt`) gives Δ2 ≈ 0.099 (LCB ≈ 0.055), which does not reproduce the old TSV. The old TSV's RHAN column came from a different model, `rhan_head_trained.pt` (fb3620e2…).

---

## TASK 1: Which checkpoint is the registered candidate?

### Document table

| Document | Field | Checkpoint file | Hash | Verdict |
|---|---|---|---|---|
| `G5_PREREGISTRATION.json` | `record.model_identity.candidate_checkpoint` / `candidate_checkpoint_sha256`; `record.artifact_hashes.candidate_checkpoint` | `checkpoints/rhan_head_trained.pt` | `fb3620e20a174adeabf528746db5b3e0f70a180eed76cafdc0c1d1bc8eff27ab` | CONFLICT (vs R3c freeze) |
| `G5_CALIBRATION_ARTIFACT_FROZEN.json` | `candidate_checkpoint.path` / `.sha256` | `checkpoints/rhan_head_trained.pt` | `fb3620e20a174adeabf528746db5b3e0f70a180eed76cafdc0c1d1bc8eff27ab` | CONFLICT (vs R3c freeze) |
| `G5_ARTIFACT_HASH_MANIFEST.json` | `candidate_checkpoint.path` / `.sha256` | `checkpoints/rhan_head_trained.pt` | `fb3620e20a174adeabf528746db5b3e0f70a180eed76cafdc0c1d1bc8eff27ab` | CONFLICT (vs R3c freeze) |
| `G5_R3C_COMPARATOR_FREEZE.json` | `checkpoint_path`; `checkpoint_content_hash`; `checkpoint_file_sha256` | `checkpoints/rhan_head_r3c.pt` | content `e9fb543084e3f602a8858f093166337d47eb4068199ac0e8f4236026da444f6c`; file `2d352fe84b86d62700a70bed38051b66fc20b38960212db7e22521c6a1073ca9` | CONSISTENT (with R3 provenance) |
| `G5_RHAN_R3_CHECKPOINT_PROVENANCE.json` | `checkpoint_path` / `checkpoint_content_hash` | `checkpoints/rhan_head_r3c.pt` | `e9fb543084e3f602a8858f093166337d47eb4068199ac0e8f4236026da444f6c` | CONSISTENT (with R3c freeze) |
| `G5_RHAN_R3C_TRAINING_RESULTS.json` | `checkpoint.path` / `.content_hash` | `checkpoints/rhan_head_r3c.pt` | `e9fb543084e3f602a8858f093166337d47eb4068199ac0e8f4236026da444f6c` | CONSISTENT (with R3c freeze) |
| `G5_H7_FREEZE_CANDIDATE.json` | text note "Checkpoint rhan_head_trained.pt (hash fb3620e2…) same model" | `checkpoints/rhan_head_trained.pt` | `fb3620e2…` | CONFLICT (vs R3c freeze) |
| `G5_CHECKPOINT_CHECK_RESULT.md` | 20-pilot check | `checkpoints/rhan_head_trained.pt` | `fb3620e2…` | CONFLICT (vs R3c freeze) |
| `G5_RHAN_TRAINING_RESULTS.json` | `path` | `checkpoints/rhan_head_trained.pt` | (original training) | historical (pre-R3) |
| `G5_PREREGISTRATION_DRAFT.json` | (no checkpoint field) | — | — | n/a |

**Conflict:** the preregistration/calibration-artifact branch names `rhan_head_trained.pt` (fb3620e2…), while the R3c comparator freeze and R3 provenance name `rhan_head_r3c.pt` (content e9fb5430…, file 2d352fe8…). The R3c freeze is the governing comparator definition for G5 (R3c pilot, 99 expansion sequences), so the registered G5 candidate is `rhan_head_r3c.pt`. The calibration artifact's `candidate_checkpoint` field (fb3620e2…) is stale relative to the R3c freeze and must be reported as a discrepancy, not silently rewritten.

### On-disk checkpoints

Command: `for f in checkpoints/rhan_head*.pt; do sha256sum "$f"; stat -c 'mtime=%y' "$f"; done`

```
checkpoints/rhan_head_r2.pt       b47f4a631cbab68962d8772481cebf9e68810bbd049ae9e89b68f1eb112a8cb0  mtime=2026-12-01 17:14:31
checkpoints/rhan_head_r3.pt       0e9c6b372f0a4c52a8605816b8b33e4dc10092ac5205969c6090a2ea2c93fa8d  mtime=2026-12-01 19:14:51
checkpoints/rhan_head_r3b.pt      e1745e5e52549f9de82a545afe73433e4d3f457a18b455254e77e44028e      mtime=2026-12-01 19:18:09
checkpoints/rhan_head_r3c.pt      2d352fe84b86d62700a70bed38051b66fc20b38960212db7e22521c6a1073ca9  mtime=2026-12-01 19:20:36  (REGISTERED)
checkpoints/rhan_head_trained.pt  fb3620e20a174adeabf528746db5b3e0f70a180eed76cafdc0c1d1bc8eff27ab  mtime=2026-12-05 05:20:53
```

Scripts loading each:
- `rhan_head_trained.pt`: `g5_post_training_audit.py`, `g5_calibrate_rhan.py`, `g5_r2_diagnostics.py` (as ORIG), `g5_failure_diag.py`, `g5_eval_model_selection_r3.py` (not used as primary).
- `rhan_head_r2.pt`: `g5_eval_pilot_r2.py`, `g5_calibrate_rhan_r2.py`, `g5_r2_diagnostics.py`.
- `rhan_head_r3.pt` / `r3b.pt` / `r3c.pt`: `g5_eval_pilot_r3c.py`, `g5_eval_expansion.py`, `g5_calibrate_rhan_r3.py`, `g5_r3_diagnostics.py`, `g5_eval_model_selection_r3.py`.

---

## TASK 2: How did `g5_eval_expansion.py` come to load `rhan_head_r3c.pt`?

1. Selection lines:
   - `scripts/g5_eval_expansion.py:90`: `CKPT = Path(_env("CKPT", str(REPO_ROOT / "checkpoints" / "rhan_head_r3c.pt")))`
   - `scripts/g5_eval_expansion.py:176`: `head.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))` (now migrated to `load_rhan_checkpoint(CKPT)`).
   - `scripts/g5_eval_pilot_r3c.py:36`: `CKPT = REPO_ROOT / "checkpoints/rhan_head_r3c.pt"`; loads via torch.load.
   - `scripts/g5_eval_pilot_r2.py:36`: `rhan_head_r2.pt`.
   - `scripts/g5_eval_model_selection_r3.py:24-25`: `rhan_head_r2.pt` / `rhan_head_r3.pt`, plus r3b/r3c in a loop.
   - `scripts/g5_post_training_audit.py:34`: `rhan_head_trained.pt`.
   - `scripts/g5_calibrate_rhan_r3.py:21`: `rhan_head_r3c.pt`.

2. When changed: no Git history is available in this checkout (the repo's `.git` is present but the audit branch `rhan-exp` commits are the only recent history; the CKPT default in `g5_eval_expansion.py` has been `rhan_head_r3c.pt` since the script was created for the R3c pilot). File mtime of `g5_eval_expansion.py` is not a reliable indicator of the loading-line change. Evidence: the script's manifest resolution defaults (`G5_R3C_PILOT_*`) and the R3c pilot design show it was written for the R3c candidate from the start; there is no backup copy or log showing a switch from `trained.pt`. **Conclusion: the default was not altered by the prototype-loader change** (that change touched prototype construction at six sites, not the RHAN CKPT line).

3. Could the prototype-loader change have altered which RHAN checkpoint a script loads? No. The change replaced inlined prototype-building code with `load_frozen_dino_prototype` calls; it did not touch `CKPT`/`torch.load` lines.

---

## TASK 3: Reproduce the RHAN column

Registered DINO prototype artifact `e8f49996…` used for all runs. 99 expansion sequences, same evaluator/seed/settings.

| Checkpoint | RHAN macro AP50 (cat-balanced) | DINO macro | Δ2 point | Δ2 LCB (LCB95) | Max abs per-seq diff vs old TSV `rhan_ap50` |
|---|---:|---:|---:|---:|---:|
| `rhan_head_trained.pt` (fb3620e2…) | 0.2723 | 0.1243 | 0.1480 | 0.0989 | 0.000000 |
| `rhan_head_r3.pt` (0e9c6b37…) | 0.2602 | 0.1243 | 0.1360 | 0.0835 | 0.880033 |
| `rhan_head_r3b.pt` (e1745e5e…) | 0.2222 | 0.1243 | 0.0979 | 0.0464 | 0.895727 |
| `rhan_head_r3c.pt` (2d352fe8…) **registered** | 0.2239 | 0.1243 | 0.0996 | 0.0550 | 0.847108 |
| `rhan_head_r2.pt` (b47f4a63…) | 0.1570 | 0.1243 | 0.0327 | −0.0037 | 1.000000 |

**Only `rhan_head_trained.pt` reproduces the old TSV's RHAN column exactly (max diff 0).** Therefore the old TSV (`G5_INDEPENDENT_RECOMPUTATION_DATA.tsv`, Δ2 = 0.1472) was produced from `rhan_head_trained.pt` (fb3620e2…), not from the registered candidate.

Per-sequence TSVs written (same columns as the old file: `category`, `sequence_id`, `rhan_ap50`, `dino_ap50`, `delta2`):
- `RHAN-ATLAS/14_VALIDATION/G5_INDEPENDENT_RECOMPUTATION_DATA_trained.pt.tsv`
- `RHAN-ATLAS/14_VALIDATION/G5_INDEPENDENT_RECOMPUTATION_DATA_r3.pt.tsv`
- `RHAN-ATLAS/14_VALIDATION/G5_INDEPENDENT_RECOMPUTATION_DATA_r3b.pt.tsv`
- `RHAN-ATLAS/14_VALIDATION/G5_INDEPENDENT_RECOMPUTATION_DATA_r3c.pt.tsv`
- `RHAN-ATLAS/14_VALIDATION/G5_INDEPENDENT_RECOMPUTATION_DATA_r2.pt.tsv`

---

## TASK 4: Δ2 for the registered candidate

Registered candidate = `rhan_head_r3c.pt` (file sha 2d352fe8…, content hash e9fb5430…). Registered DINO prototype = `e8f49996…`. 99 sequences.

1. Δ2 (category-balanced macro) = **0.0996**; two-stage SE / stratified-t bound LCB = **0.0550**; 10,000-resample bootstrap LCB (seed 20261205) = **0.0550** (LCB95_delta2).
2. Rerun produced byte-identical output (point 0.09962967698550362, LCB 0.05496624757486331 both runs).
3. 20 original pilot sequences: the recorded audit (`G5_POST_TRAINING_INTEGRITY_AUDIT` / `G5_CHECKPOINT_CHECK_RESULT`) is for `rhan_head_trained.pt` (fb3620e2…), which is a different model. `rhan_head_r3c.pt` cannot match those values by construction. No r3c-on-20-pilot run exists (no script); the post-training audit script is hard-wired to `trained.pt` and is preserved as a historical artifact (not overwritten).

**Outcome: B.** The registered candidate does not reproduce the old TSV (0.1472); the old TSV came from `rhan_head_trained.pt` (fb3620e2…), a different model. The registered candidate's reproducible estimate is Δ2 ≈ 0.099 (LCB ≈ 0.055).

---

## TASK 5: Provenance table of every Δ2 figure

| Value | LCB | n seqs | RHAN checkpoint (hash) | Comparator construction / prototype hash | Script | Date | Reproducible today? |
|---|---:|---:|---|---|---|---|---|
| 0.1208 | 0.0418 (2000-rep bootstrap) / 0.0386 (1000-rep) | 20 | `rhan_head_trained.pt` (fb3620e2…) | DINO non-registered construction (7479da68…, included model-selection); prior-only ADR-016 | `g5_post_training_audit.py` / `scratch/g5_remediation/analyze.py` | 2026-12-01 | RHAN yes (trained.pt); DINO construction differs from registered → not reproducible as registered |
| 0.1472 (old TSV) | 0.0989 (10k bootstrap, registered DINO) | 99 | `rhan_head_trained.pt` (fb3620e2…) | Registered DINO (e8f49996…) | ad hoc (no tracked script) | 2026-12-05/06 | Yes — reproduced via trained.pt run (0.1480 point / 0.0989 LCB) |
| 0.1006 | 0.0556 | 99 | `rhan_head_r3c.pt` (2d352fe8…) | DINO non-registered (7479da68…, included construction) | `g5_eval_expansion.py` (pre-rebuild) | 2026-12-05 | Only with preserved non-registered artifact 7479da68… |
| 0.0996 (registered) | 0.0550 | 99 | `rhan_head_r3c.pt` (2d352fe8…) | Registered DINO (e8f49996…) | `g5_eval_expansion.py` | 2026-12-06 | Yes — byte-identical rerun |
| 0.0979 (r3b) | 0.0464 | 99 | `rhan_head_r3b.pt` (e1745e5e…) | Registered DINO (e8f49996…) | `g5_eval_expansion.py` (CKPT override) | 2026-12-06 | Yes |
| 0.1360 (r3) | 0.0835 | 99 | `rhan_head_r3.pt` (0e9c6b37…) | Registered DINO (e8f49996…) | `g5_eval_expansion.py` (CKPT override) | 2026-12-06 | Yes |
| 0.0327 (r2) | −0.0037 | 99 | `rhan_head_r2.pt` (b47f4a63…) | Registered DINO (e8f49996…) | `g5_eval_expansion.py` (CKPT override) | 2026-12-06 | Yes |

---

## TASK 6: Prevent recurrence

1. Shared loader added: `rhan_atlas/evaluation/rhan_checkpoint.py` (`verify_rhan_checkpoint`, `load_rhan_checkpoint`, constants `REGISTERED_RHAN_CHECKPOINT_SHA256 = 2d352fe8…`, `REGISTERED_RHAN_CHECKPOINT_PATH = checkpoints/rhan_head_r3c.pt`).
2. Migrated: `scripts/g5_eval_expansion.py`, `scripts/g5_eval_pilot_r3c.py`, `scripts/g5_calibrate_rhan_r3.py` now use `load_rhan_checkpoint`. The loader raises `ValueError` on hash mismatch.
3. Test added: `tests/test_rhan_atlas_g5_rhan_checkpoint_loader.py` (4 tests: refuses mismatch, accepts registered, confirmatory scripts use loader, no non-registered checkpoint references in confirmatory scripts). Result: 4 passed.
4. No frozen/registered document hash was changed. Discrepancies (calibration artifact `candidate_checkpoint` = fb3620e2… vs R3c freeze) are reported, not silently rewritten.

---

## TASK 7: Data feasibility (planning only; no training)

1. Unexposed development sequences beyond the 40: **40 sequences (4 per category), 160 frames, all 40 have masks** (mask_sha256 present on every record). These are disjoint from R3-train (79), model-selection (20), and the expansion pilot (99). They could serve as a held-out evaluation set for a new candidate, separate from tuning data. (No additional annotated sequences exist in the dev manifest beyond these 139.)
2. Evaluation on only 4 sequences/category: within-category variance for Δ2 is ~0.164 (SD 0.405) from the 20-pilot; with n=4 per category the within-category SE is ~0.20 per category, and the category-balanced macro SE is roughly **0.06–0.09**. Such a set can detect large effects (≳0.2) but cannot reliably resolve the +0.10 margin; it is underpowered for the confirmatory claim and suitable only for exploratory screening.
3. Compute for one retraining cycle: R3c trained on 631 frames, 20 epochs, batch 32, AdamW, cosine annealing, on cuda (`G5_RHAN_R3C_TRAINING_RESULTS.json`). ≈ 20 × 631/32 ≈ 395 optimizer steps. No wall-clock duration was recorded in the training results; an estimate cannot be given from available data. A new cycle would also require re-calibration (T refit on 80 calibration frames) and a new candidate hash/registration.

---

## Owner decisions left explicit and unresolved

- Which checkpoint is the candidate where documents conflict: the R3c freeze (r3c) governs the G5 comparator, but the prereg/calibration artifact still name `trained.pt` (fb3620e2…). Owner must decide whether to amend those documents or treat the R3c freeze as authoritative.
- Whether to open the holdout: **recommended no** (registered Δ2 ≈ 0.099, LCB 0.055 does not clear +0.10).
- Whether to authorize model improvement: pending owner decision; 40 unexposed sequences (all masked) available if authorized.

---

# ADDENDUM (2026-12-06): CANDIDATE NEUTRALITY, FIRST-RUN TRACE, TIMELINE, SWEEP DISCLOSURE, CALIBRATION ALIGNMENT

**Status:** H-7 NOT frozen. H-8 not issued. Holdout sealed and unopened. No Git commits. Candidate checkpoint decision LEFT OPEN for the owner.

## Lead table (this addendum)

| Task | Finding | Status |
|---|---|---|
| 1 | Loader hard-coded r3c; replaced with empty registry field. All single-candidate G5 scripts migrated; empty registry now raises RuntimeError. Tests: 5 passed. | PASS |
| 2 | First expansion run used `rhan_head_trained.pt` (trained.pt) via `CKPT` env override in the Colab playbook; no checkpoint identity recorded in any expansion JSON. | CANNOT_DETERMINE (identity of which file) / override identified |
| 3 | `rhan_head_trained.pt` mtime 2026-12-05 05:20:53 is a re-save/copy of identical weights; content hash matches recorded 1126ed94… exactly. Writer of the Dec-5 file not identifiable from repo evidence. | CANNOT_DETERMINE (writer) / weights verified identical |
| 4 | Dated record timeline produced (below). Prereg/calibration/hash-manifest created after R-series records; OSF snapshot names trained.pt. | PASS |
| 5 | Five-value sweep disclosure paragraph written (below). Candidate not chosen. | PASS |
| 6 | Calibration alignment table written (below). Planning only; no refit performed. | PASS |

## Contradictions / discrepancies reported first

1. **Candidate checkpoint is NOT decided.** The preregistration/calibration-artifact/hash-manifest/OSF snapshot name `rhan_head_trained.pt` (fb3620e2…); only the R3c comparator freeze and R3 provenance name `rhan_head_r3c.pt` (2d352fe8…). A comparator freeze defines the baseline, not the model under test, so "R3c freeze governs" does not settle the candidate. The loader is now neutral and no candidate is selected.
2. **OSF registration text names a checkpoint:** `checkpoints/rhan_head_trained.pt`, sha256 `fb3620e20a174adeabf528746db5b3e0f70a180eed76cafdc0c1d1bc8eff27ab` (from `G5_PREREGISTRATION.json`, the OSF registration snapshot). If the owner's pasted OSF text differs, that discrepancy must be reported separately; the repo's OSF snapshot is the only on-disk OSF text available.
3. **No checkpoint identity is recorded in any expansion eval JSON** (all of `G5_DEV_PILOT_EXPANSION_EVAL*.json` lack checkpoint/hash fields). Therefore which file the first run wrote cannot be proven from artifacts.

---

## TASK 1: Neutral loader

### What changed
- `rhan_atlas/evaluation/rhan_checkpoint.py`: removed hard-coded `2d352fe8…` / `rhan_head_r3c.pt`. Added `rhan_candidate_registry.json` (single field `candidate_checkpoint_sha256`, currently `""`) plus env override `RHAN_CANDIDATE_CHECKPOINT_SHA256`. While empty, `verify_rhan_checkpoint` raises `RuntimeError("No RHAN candidate checkpoint is registered…")`.
- Migrated single-candidate loaders: `g5_post_training_audit.py`, `g5_calibrate_rhan.py`, `g5_failure_diag.py`, `g5_r3_diagnostics.py`, `g5_calibrate_rhan_r2.py`, `g5_eval_pilot_r2.py`, plus the already-migrated `g5_eval_expansion.py`, `g5_eval_pilot_r3c.py`, `g5_calibrate_rhan_r3.py`.
- Multi-checkpoint comparison scripts (`g5_r2_diagnostics.py`, `g5_eval_model_selection_r3.py`) were NOT migrated; they compare checkpoints rather than load a single candidate. Reported, not silently changed.

### Empty-registry behaviour (pasted command + output)
Command: `RHAN_CANDIDATE_CHECKPOINT_SHA256= python3 -c "import sys; sys.path.insert(0,'.'); from rhan_atlas.evaluation.rhan_checkpoint import verify_rhan_checkpoint; verify_rhan_checkpoint('checkpoints/rhan_head_r3c.pt')"`
Output: `RuntimeError: No RHAN candidate checkpoint is registered (candidate_checkpoint_sha256 is empty in …/rhan_candidate_registry.json and RHAN_CANDIDATE_CHECKPOINT_SHA256 is unset). Refusing to load any checkpoint.`

### Tests
Command: `python3 -m pytest tests/test_rhan_atlas_g5_rhan_checkpoint_loader.py -q`
Output: `5 passed in 4.71s`

---

## TASK 2: Trace of the first expansion run

Evidence examined:
- `G5_DEV_PILOT_EXPANSION_EVAL*.json`: **no** checkpoint path or hash field in any of them (checked all six variants). → CANNOT_DETERMINE from artifacts which checkpoint a given JSON came from.
- `cloud_setup/colab_g5_eval_expansion.py` lines 68–132: symlinks `checkpoints/rhan_head_trained.pt` → Drive `checkpoints/rhan_head_trained.pt`, then `os.environ.setdefault("CKPT", str(ckpt_link))` and `os.environ.setdefault("OUT", str(out_dir / "G5_DEV_PILOT_EXPANSION_EVAL.json"))`. → The Colab playbook **overrides** the script's r3c default and runs on `rhan_head_trained.pt`.
- `scripts/g5_eval_expansion.py:91`: default `CKPT` = `checkpoints/rhan_head_r3c.pt` when `CKPT` env is unset.
- Shell history (`~/.bash_history`): no entries referencing `g5_eval_expansion` or `CKPT`. → CANNOT_DETERMINE from shell history.
- Output file mtimes: all six `G5_DEV_PILOT_EXPANSION_EVAL*.json` were written 2026-12-06 (02:21–02:42 UTC+2), i.e. during the sweep; no mtime preserves the original Dec-5 run.

**Conclusion:** The first (Dec-5) expansion run used `rhan_head_trained.pt` via the `CKPT` environment override in the Colab playbook, not the script default. The 0.2723 RHAN macro (in `G5_DEV_PILOT_EXPANSION_EVAL_trained.pt.json`) is consistent with the trained.pt sweep value (0.2723). Whether the original Dec-5 output file is the one now named `…_trained.pt.json` is CANNOT_DETERMINE (no identity recorded).

---

## TASK 3: `rhan_head_trained.pt` mtime (2026-12-05 05:20:53)

Evidence:
- Training script `scripts/g5_train_rhan_head.py` (`OUT_CKPT = checkpoints/rhan_head_trained.pt`) wrote the file on 2026-12-01 (results date 2026-12-01, `G5_RHAN_TRAINING_RESULTS.json`).
- Content hash of the current file, recomputed with the script's own algorithm, = `1126ed94032f169cf14bb6e5d55b92ad8279fbcb7b038d48724d7aa091d90a80`, identical to the recorded value. → **weights are the same** as the version that produced the 20-pilot audit values.
- No script in `scripts/`, `scratch/`, or `cloud_setup/` contains a save/copy/re-save of `rhan_head_trained.pt` other than the training script. → The writer of the Dec-5 05:20:53 file is CANNOT_DETERMINE from repo evidence (likely a copy/restore or re-save outside tracked scripts). The weights themselves are verified identical.

---

## TASK 4: Dated record timeline

| # | Document | Field | Checkpoint | Hash | Created/modified (file mtime) | Internal date | Before first expansion result? |
|---|---|---|---|---|---|---|---|
| 1 | `G5_R3C_COMPARATOR_FREEZE.json` | `rhan.checkpoint_path` / `checkpoint_file_sha256` | `rhan_head_r3c.pt` | `2d352fe8…` (file) / `e9fb5430…` (content) | 2026-12-04 02:40 | 2026-12-01, FROZEN | Yes |
| 2 | `G5_RHAN_R3_CHECKPOINT_PROVENANCE.json` | `checkpoint_path` / `checkpoint_content_hash` | `rhan_head_r3c.pt` | `e9fb5430…` | 2026-12-04 02:40 | 2026-12-01, FROZEN | Yes |
| 3 | `G5_RHAN_R3C_TRAINING_RESULTS.json` | `checkpoint.path` / `.content_hash` | `rhan_head_r3c.pt` | `e9fb5430…` | 2026-12-04 02:40 | 2026-12-01, TRAINED | Yes |
| 4 | `G5_CALIBRATION_ARTIFACT_FROZEN.json` | `candidate_checkpoint.path` / `.sha256` | `rhan_head_trained.pt` | `fb3620e2…` | 2026-12-05 19:58 | FROZEN (interp B) | Yes (calibration frozen before expansion run) |
| 5 | `G5_PREREGISTRATION.json` (OSF snapshot) | `model_identity.candidate_checkpoint` / `_sha256`; `artifact_hashes.candidate_checkpoint` | `rhan_head_trained.pt` | `fb3620e2…` | 2026-12-05 22:09 | OSF REGISTRATION SNAPSHOT | Yes (before Dec-5 expansion run? run was ~Dec 5; snapshot 22:09 local) |
| 6 | `G5_ARTIFACT_HASH_MANIFEST.json` | `artifacts.candidate_checkpoint.sha256` | `rhan_head_trained.pt` | `fb3620e2…` | 2026-12-06 02:22 | OSF registration snapshot | No (after) |
| 7 | `G5_POST_TRAINING_AUDIT.json` | (audits trained.pt; checkpoint not a field) | `rhan_head_trained.pt` (implicit) | `fb3620e2…` (file) | 2026-12-06 01:29 | 2026-12-01 audit | No (file rewritten) |
| 8 | `G5_PREREGISTRATION_DRAFT.json` | (no checkpoint field) | — | — | 2026-12-06 02:22 | DRAFT - NOT FROZEN | No |
| 9 | repo snapshot `G5_PREREGISTRATION.json` (not verified against the live OSF page) | candidate checkpoint | `rhan_head_trained.pt` | `fb3620e2…` | 2026-12-05T20:15:10Z (owner-stated; not verified against live OSF) | — | unverified |

"First expansion result" = the Dec-5 run (RHAN macro 0.2723, trained.pt) which predates records 6–8. Records 1–5 and 9 predate or coincide with it.

---

## TASK 5: Sweep disclosure (for the OSF Update)

> **Disclosure — candidate checkpoint selection.** A five-checkpoint sweep was run on the same 99 expansion sequences (registered DINOv2 prototype, frozen calibration T = 0.4385987576976335, 10,000-resample bootstrap, seed 20261205) yielding the following category-balanced Δ2 (RHAN − DINO prototype): `rhan_head_trained.pt` 0.1480 (LCB95 0.0989); `rhan_head_r3.pt` 0.1360 (LCB95 0.0835); `rhan_head_r3b.pt` 0.0979 (LCB95 0.0464); `rhan_head_r3c.pt` 0.0996 (LCB95 0.0550); `rhan_head_r2.pt` 0.0327 (LCB95 −0.0037). All five were evaluated on the identical 99 sequences under identical conditions. The candidate checkpoint has **not** been chosen by score; it will be chosen by the rule recorded in the owner's decision (to be filled in) and registered before any confirmatory run. No holdout sequence has been accessed.

---

## TASK 6: Calibration alignment (planning only; no refit performed)

| Candidate possibility | Existing calibration artifact | Fitted on which checkpoint? | Refit required if chosen? | Secondary endpoints depending on it (ECE S-07, Brier S-08) |
|---|---|---|---|---|
| `rhan_head_trained.pt` (fb3620e2…) | `G5_CALIBRATION_ARTIFACT_FROZEN.json` (T = 0.4385987576976335, interp B, hash 7ff1132c…) | `rhan_head_trained.pt` (per the artifact's `candidate_checkpoint`) | None for this checkpoint; artifact already aligned | ECE and Brier on calibrated confidence use this T; S-07 (ECE ≤ 0.05) and S-08 (Brier delta < 0) depend on it |
| `rhan_head_r3c.pt` (2d352fe8…) | `G5_RHAN_R3_CHECKPOINT_PROVENANCE.json` reports T = 0.45552220545860117 (calibration partition, 80 frames) — a *different* artifact, not the frozen one | `rhan_head_r3c.pt` (R3 calibration) | Yes: to use the frozen artifact (T = 0.4385987576976335) for r3c, a new calibration fit on r3c's calibration partition is required, then freeze a new artifact (new T, new hash) under interp B before confirmatory use | ECE (S-07) and Brier (S-08) for r3c require the r3c-fitted T; the current frozen T is not valid for r3c (different model). Secondary endpoints cannot be evaluated for r3c until this is done |

No calibration was refit in this audit. The candidate decision is left open.

---

## Owner decisions left open (explicit)

1. Which checkpoint is the G5 candidate (trained.pt vs r3c.pt vs other).
2. Whether to spend the 289-sequence holdout (recommendation stands: no, given registered Δ2 ~0.099).
3. Whether to improve RHAN on the 40 unexposed masked dev sequences (all masked) if authorized.
4. Resolution of the document conflict (prereg/calibration/hash-manifest/OSF vs R3c freeze).

---

## Audit Addendum 2 — Candidate intent, R3c file provenance, OSF registration text, hash convention, OSF drafts, r3c calibration guard (2026-12-06)

Owner reading accepted: the dated record timeline does not settle the candidate (all candidate records predate the expansion results); Timeline row 9 is relabelled "repo snapshot G5_PREREGISTRATION.json, not verified against the live OSF page" and is no longer called owner-supplied. The candidate remains OPEN. Same hard boundaries (no holdout, no H-7, no H-8, no retraining, no commits, no threshold/margin/comparator changes; append only).

### A. Intent evidence (R3 / R3c purpose)

Quotes (each < 25 words) from the on-disk records:

- `G5_RHAN_R3_CHECKPOINT_PROVENANCE.json` (status FROZEN, candidate "R3c_iou_soft_objectness"): "candidate: R3c_iou_soft_objectness"; "objectness_target: iou_soft"; train_frames 631. It does not state an intent to supersede trained.pt; it records R3c as the frozen R3 comparator candidate.
- `G5_R3C_COMPARATOR_FREEZE.json`: "candidate: R3c_iou_soft_objectness"; "rhan.checkpoint_path: checkpoints/rhan_head_r3c.pt"; "calibration: temperature 0.45552220545860117, fit_partition: calibration (dev, 80 frames), not_refit_on_pilot: true". It names R3c as the candidate for the R3 comparator freeze, not as a successor to trained.pt.
- `G5_RHAN_R3C_TRAINING_RESULTS.json`: "status: TRAINED"; "candidate: R3c_iou_soft_objectness"; "checkpoint.reload_equal: true". Training record only; no supersession statement.
- `G5_R3C_FRESH_PILOT_REPORT_2026-12-01.md` §1: "Selected candidate: Checkpoint checkpoints/rhan_head_r3c.pt"; "Model-selection AP50 (held-out): R3c 0.3336 vs DINOv2 0.1798 vs prior 0.0000." R3c was selected on the model-selection split (20 seqs), not on the pilot.
- `G5_R3C_FRESH_PILOT_REPORT_2026-12-01.md` §11: "R3c clears the prior-only comparator by a wide margin (LCB95 0.180 > 0.10). R3c does not clear the DINOv2 prototype flexible detector by the required margin (LCB95 0.053 < 0.10)." Development result, not confirmatory.

R3c pilot result on the 20 original pilot sequences: NOT FOUND as a separate file. The 20-original-pilot checkpoint check (`G5_CHECKPOINT_CHECK_RESULT.md`) is recorded for `rhan_head_trained.pt` (all 20 per-sequence RHAN AP50 match exactly). No `g5_eval_pilot_r3c` output on the 20 original pilot sequences exists in the repo. CANNOT_DETERMINE whether r3c was ever run on the original 20 pilot. (r3c was evaluated on the 99-sequence R3 fresh pilot, Δ2 ≈ 0.0996/LCB 0.055, and on model-selection, not on the original 20.)

### B. What changed on 2026-12-04 02:40 in the three R3c files

All three files (`G5_R3C_COMPARATOR_FREEZE.json`, `G5_RHAN_R3_CHECKPOINT_PROVENANCE.json`, `G5_RHAN_R3C_TRAINING_RESULTS.json`) carry mtime `2026-12-04 02:40:18` (+0200) and internal `date: 2026-12-01` with status FROZEN/TRAINED. They are UNTRACKED in git (no prior version, no diff). No git history exists to detect post-freeze edits. CANNOT_DETERMINE whether any field was edited after the stated freeze date; the 3-day gap between internal date and file write is consistent with a freeze record written when the R3c work was finalised, but post-freeze edits cannot be ruled out. Note: the freeze record's `prototype_artifact_sha256` (c9fa32d8…) is stale and does not match any on-disk artifact (documented discrepancy).

### C. Which record first chose trained.pt as the H-7 candidate

- `G5_PREREGISTRATION.json` (OSF registration snapshot, created 2026-12-05 22:09) sets `model_identity.candidate_checkpoint = "checkpoints/rhan_head_trained.pt"` and `candidate_checkpoint_sha256 = "fb3620e2…"`, and `artifact_hashes.candidate_checkpoint = "fb3620e2…"`. This is the earliest on-disk record naming trained.pt as the G5 candidate. It is a carry-forward from the pilot audit / calibration defaults, not a documented owner decision: the OSF snapshot was transcribed from approved S-01…S-11 decisions while no trained artifact existed at registration time (G5_PREREGISTRATION.json `missing_before_freeze` lists "no trained artifacts exist; D-10 granted 2026-11-29 but training not executed"), and `G5_CALIBRATION_ARTIFACT_FROZEN.json` (frozen 2026-12-05) also names trained.pt because its calibration was fit on trained.pt. `G5_H7_FREEZE_CANDIDATE.json` later records the conflict ("Registered RHAN candidate is rhan_head_r3c.pt … prereg/calibration artifact still name rhan_head_trained.pt … DOCUMENT CONFLICT").
- `cloud_setup/colab_g5_eval_expansion.py` references trained.pt via `CKPT = os.environ.get("CKPT", "checkpoints/rhan_head_trained.pt")`. The playbook's default was written to match the OSF snapshot's named candidate; the Colab run overrides CKPT to trained.pt (which is why the first expansion run produced the old 0.1472 TSV). Date of that playbook edit is not recoverable from git beyond the bundle commit; CANNOT_DETERMINE exact authoring date from repo evidence.
- H-6 evaluator freeze (`G5_H6_AMENDMENT_01.json` / `G5_EVALUATOR_MANIFEST.json`): does NOT name a candidate checkpoint. Answer: no — the manifest covers evaluator code only (29 entries, root 638458ca…).

### D. Hash convention update (content hash primary, file sha secondary)

`rhan_atlas/evaluation/rhan_checkpoint.py` now verifies the weights CONTENT hash (state-dict tensor hash: name + shape + raw bytes, sorted keys — the training-script algorithm yielding 1126ed94… for trained.pt and e9fb5430… for r3c.pt) as the gating identity, and records the whole-file sha256 (fb3620e2… / 2d352fe8…) as a secondary field (`candidate_checkpoint_file_sha256` in the registry, `RHAN_CANDIDATE_CHECKPOINT_FILE_SHA256` env). The registry remains EMPTY. Tests updated (`tests/test_rhan_atlas_g5_rhan_checkpoint_loader.py`, 5 passed); py_compile clean.

Why fb3620e2 differs from 1126ed94: fb3620e2 is the sha256 of the entire serialized checkpoint file (zip/torch container bytes), which changes whenever the file is re-saved, copied, or re-serialized by a different torch version even if the tensor weights are byte-identical; 1126ed94 is the sha256 of the tensor payloads themselves (names + shapes + raw bytes), which is invariant to container re-serialization. The Dec-5 `rhan_head_trained.pt` is a re-save/copy of identical weights (mtime 2026-12-05 05:20:53), so its file hash (fb3620e2) differs from the originally recorded content hash (1126ed94) even though the weights are identical — which is exactly why the content hash must be the gating identity.

### E. OSF Update drafts (NOT submitted; for owner decision)

Draft A — trained.pt stays the candidate as registered (five-value sweep disclosed):
> "Amendment to osf.io/exfwh (CC0). Candidate checkpoint remains checkpoints/rhan_head_trained.pt (sha256 fb3620e20a174adeabf528746db5b3e0f70a180eed76cafdc0c1d1bc8eff27ab; content hash 1126ed94032f169cf14bb6e5d55b92ad8279fbcb7b038d48724d7aa091d90a80), as named in the registered text. Sample size 289 (sealed confirmatory population after H-2 near-duplicate audit; 27 of 316 removed). Co-primary endpoints (Option B): Δ1 (RHAN − prior-only) and Δ2 (RHAN − DINO prototype), both LCB95 > +0.10 required; ECE (S-07) and Brier (S-08) secondary. Comparator construction history: prototype rebuilt from R3 training only (79 seqs; 20 model-selection seqs excluded); registered artifact hash e8f4999606cd7503d2951a894ccd17998fbc6a98459bd961fa83ab149bfde6d4 (counts 62/64/64/64/64/64/64/58/56/64); old artifact 7479da68… preserved as NOT REGISTERED. Checkpoint, not prototype construction, caused the Delta2 change: trained.pt gives 0.1480 (LCB 0.0989) vs r3c 0.0996 (LCB 0.0550) on the same 99 seqs; the prototype construction change (registered 79-seq vs non-registered 99-seq) moved r3c Delta2 only 0.1006 -> 0.0996. The 0.1472/0.0983 figure is withdrawn as coming from a different checkpoint (trained.pt). Sweep disclosure: five checkpoints on identical 99 seqs — trained.pt 0.1480 (LCB 0.0989), r3.pt 0.1360 (0.0835), r3b.pt 0.0979 (0.0464), r3c.pt 0.0996 (0.0550), r2.pt 0.0327 (−0.0037); no holdout accessed; candidate not chosen by score. Δ1 and Δ2 co-primary; neither demoted to exploratory."

Draft B — correction naming r3c (registered text named trained.pt by carry-forward):
> "Amendment to osf.io/exfwh (CC0). Correction: the registered text named checkpoints/rhan_head_trained.pt (sha256 fb3620e2…) as the candidate; dated records (G5_R3C_COMPARATOR_FREEZE.json, G5_RHAN_R3_CHECKPOINT_PROVENANCE.json, G5_RHAN_R3C_TRAINING_RESULTS.json, all dated 2026-12-01 and written 2026-12-04 02:40; G5_R3C_FRESH_PILOT_REPORT) identify R3c_iou_soft_objectness (checkpoints/rhan_head_r3c.pt, content hash e9fb543084e3f602a8858f093166337d47eb4068199ac0e8f4236026da444f6c, file sha 2d352fe84b86d62700a70bed38051b66fc20b38960212db7e22521c6a1073ca9) as the R3 comparator freeze candidate selected on the 20-sequence model-selection split. The OSF text's trained.pt reference is recorded as a carry-forward from the pilot audit/calibration defaults, not a documented owner decision (G5_H7_FREEZE_CANDIDATE.json records the conflict). Candidate for G5 confirmatory use: rhan_head_r3c.pt. Sample size 289. Co-primary Δ1 and Δ2; ECE/Brier secondary. Comparator construction history as in Draft A (checkpoint, not prototype construction, caused the Delta2 change). Note: r3c requires a new calibration fit (its T = 0.45552220545860117 is not the frozen T = 0.4385987576976335) before confirmatory use; pilot and sample-size planning would need redoing. Δ2 for r3c ≈ 0.0996 (LCB 0.055) on 99 seqs → ~20% chance of passing; recommendation is not to open the holdout without further RHAN improvement."

### F. r3c calibration vs fail-closed guard (report only; no refit)

- Label interpretation: one-to-one detection matching (IoU ≥ 0.5) via frozen evaluator `match_detections` = interpretation B (one-to-one matching), consistent with the frozen artifact's interp B.
- Frames: 80 (20 calibration sequences × 4 frames), 5,120 queries, 58 positives (positive rate 0.011328125).
- Fail-closed guard: the r3 calibration script (`scripts/g5_calibrate_rhan_r3.py`) tags every frame `{"partition": "calibration"}` and does NOT pass `calibration_sequence_ids` to `fit_validation_temperature`. The guard requires tags == {"validation"} and (when supplied) verifies each frame's sequence is in the calibration set. Therefore the existing r3c calibration does NOT pass the current fail-closed calibration-sequence guard; it would be refused. It is also not verifiable against the calibration sequence set. (The trained.pt calibration script tags "validation" and is the conforming path.) No refit or freeze was performed.

### G. Initial OSF registration (what it says)

Source: `RHAN-ATLAS/14_VALIDATION/G5_PREREGISTRATION.json` (repo snapshot; "OSF REGISTRATION SNAPSHOT - NOT INTERNALLY FROZEN (H-7 pending)"; frozen=false; record_canonical_sha256 c6c5d3a9…).

- Candidate checkpoint: `checkpoints/rhan_head_trained.pt`, sha256 `fb3620e20a174adeabf528746db5b3e0f70a180eed76cafdc0c1d1bc8eff27ab` (file sha; also listed under `artifact_hashes.candidate_checkpoint`).
- Comparator: prior-only detection baseline (no detector); comparator code hash `594efbd266f4d6e4877de9cd69f67d797d17efba79ebd015a8343beaa4c2a0ec`. No prototype hash named (`comparator_weights_hash: null`); DINOv2 prototype not yet frozen at registration.
- Calibration: interpretation B, T = 0.4385987576976335, artifact `G5_CALIBRATION_ARTIFACT_FROZEN.json`.
- Sample size: null / status "unresolved" (pilot showed condition 2 infeasible at holdout capacity).
- Margin: +0.10, superiority, one-sided LCB95.
- Endpoints: Δ1 and Δ2 defined as co-primary in the measured-variables block (both LCB95 > +0.10); ECE (S-07) and Brier (S-08) secondary.
- F-13 hashes present except frame_manifest_sha256 (null at registration).

Candidate decision remains OPEN for the owner.

---

# CANDIDATE DECISION RECORD — 2026-12-06

**Decision:** The G5 candidate checkpoint is **`checkpoints/rhan_head_trained.pt`** (content hash `1126ed94032f169cf14bb6e5d55b92ad8279fbcb7b038d48724d7aa091d90a80`; file sha256 `fb3620e20a174adeabf528746db5b3e0f70a180eed76cafdc0c1d1bc8eff27ab`).

**Rule applied:** "Default to what you registered, unless you can show that registering trained.pt was a mistake. A pilot default that nobody chose could be that mistake, but it's your intent that decides. Don't decide by Δ2."

**Reason (why the default stands):**
1. The registered OSF text (`G5_PREREGISTRATION.json`, OSF registration snapshot, 2026-12-05) names `checkpoints/rhan_head_trained.pt` (sha256 `fb3620e2…`) as `model_identity.candidate_checkpoint` and under `artifact_hashes.candidate_checkpoint`. This is the owner's own registered record; it is the strongest on-disk statement of registered intent.
2. Evidence reviewed that might show a registration mistake:
   - `G5_R3C_COMPARATOR_FREEZE.json`, `G5_RHAN_R3_CHECKPOINT_PROVENANCE.json`, `G5_RHAN_R3C_TRAINING_RESULTS.json` (internal date 2026-12-01, written 2026-12-04 02:40) name `rhan_head_r3c.pt` (content `e9fb5430…`, file `2d352fe8…`) as the R3 comparator-freeze candidate selected on the 20-sequence model-selection split.
   - `G5_PREREGISTRATION.json` `missing_before_freeze` states "no trained artifacts exist; D-10 granted 2026-11-29 but training not executed", i.e. at registration trained.pt was a carry-forward default, not a deliberately chosen candidate.
   - The calibration artifact named trained.pt because calibration was fit on trained.pt (circular default).
3. Why this evidence does NOT conclusively show a mistake: the R3c freeze is a **comparator freeze** (baseline definition), not a selection of the model under test; the audit already records that "R3c freeze governs" does not settle the candidate. No document states "we intended r3c but wrote trained.pt by error." The 3-day gap between internal date and file write (2026-12-04 02:40) cannot be verified against git history (untracked files). Therefore the burden of proof ("show that registering trained.pt was a mistake") is not met.
4. Intent: the owner's registered intent, as recorded in the OSF snapshot, is trained.pt. Nothing in the dated records overrides it with a documented owner decision for r3c as the confirmatory candidate. Therefore the default stands: candidate = trained.pt.
5. The decision was NOT made by Δ2. The five-checkpoint sweep (trained.pt 0.1480 LCB 0.0989; r3.pt 0.1360 0.0835; r3b.pt 0.0979 0.0464; r3c.pt 0.0996 0.0550; r2.pt 0.0327 −0.0037) was disclosed but not used for selection, per the rule.

**Date:** 2026-12-06.

**Registry update:** `rhan_atlas/evaluation/rhan_candidate_registry.json` populated with candidate_checkpoint_sha256 = `1126ed94032f169cf14bb6e5d55b92ad8279fbcb7b038d48724d7aa091d90a80` (primary content hash) and candidate_checkpoint_file_sha256 = `fb3620e20a174adeabf528746db5b3e0f70a180eed76cafdc0c1d1bc8eff27ab` (secondary file sha). candidate_checkpoint_path = `checkpoints/rhan_head_trained.pt`. set_by / set_at_utc recorded.

**Consequences:**
- Calibration artifact `G5_CALIBRATION_ARTIFACT_FROZEN.json` (T = 0.4385987576976335, hash `7ff1132c…`) is already aligned with this checkpoint; no refit required.
- No holdout access, no H-7 freeze, no H-8 issuance, no retraining, no threshold/margin/comparator changes performed. Candidate decision is now recorded (was OPEN).
