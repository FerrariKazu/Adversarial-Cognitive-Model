# WP10 design - Lifelong refinement protocol (D-200..209)

Status: APPROVED with changes (review round 4, 2026-12-19). No code written yet; tests first, then implementation.

## Goal

RHAN can improve after deployment without breaking the scientific guarantees. A refinement never
edits a sealed run. It creates a NEW child run with a parent link, refits only what the protocol
allows, and is promoted only if it is not worse than the parent on a frozen reference set.

No WP10 code exists yet. This note defines the data model, directory layout, command sketch,
reuse points, failure modes and tests for approval.

## Fixed principles (not renegotiated)

1. New data arrives in a `RefinementBatch` with provenance and a rights tag (`research_only` or
   `cleared`). The existing sequence-level split machinery divides it into new TRAIN/CALIB/DEV.
   The parent's sealed TEST partition is never read, touched, enlarged or reused for refinement.
2. Allowed refits: calibrators, open-set reference sets/thresholds (existing leave-class-out
   procedure), class-conditional statistics, and optionally heads behind a configurable switch
   that is OFF by default.
3. Every child records `parent_run_identity`, data hashes, and a diff of what changed. The
   parent's run identity is unchanged.
4. Drift monitors (feature-statistics shift, confidence-histogram shift; reuse
   `fit_shift_detector`) produce a report that RECOMMENDS refinement. They never trigger it.
5. Promotion requires a paired non-inferiority check on a frozen reference set with margins from
   a prereg FILE. Margins are an input; WP10 implements the test with the existing paired
   bootstrap. Promotion writes a control-plane note (not evidence) to the audit log.
   Rollback to the parent is one command.
6. Nothing learned in a refinement flows back into a frozen prereg or gate result of the parent.

## Data model

Proposed module: `rhan/refinement/` (new package; central CLI/registry wiring after approval).

### `RefinementBatch`

- `batch_id`: content-derived id, e.g. `sha256_obj({dataset, provenance, rights, rows_hash})[:16]`.
- `parent_run_identity`: identity hash of the parent run this batch is proposed for.
- `source`: dataset id, path/root (runtime path excluded from identity), accession or provenance
  note, creation time, who supplied it.
- `rights_tag`: `"cleared"` or `"research_only"` (missing/unknown is treated as
  `"research_only"`; fail closed).
- Rows: image ids/hashes, sequence ids, labels (if any), frame ids, and precomputed feature/pose
  references where applicable; raw images are not copied into a run directory.
- Checks:
  - every row is checked against the parent's recorded splits (`splits.json` / sealed TEST ids).
    Any row whose image hash or sequence id is in the parent's sealed TEST is REFUSED (not
    silently dropped).
  - split with `stratified_partition(sequence_classes, salt="refine:"+batch_id, ...)` using the
    existing fractions to make new TRAIN/CALIB/DEV; `check_disjoint` and `partition_hash` are
    called. No TEST role is created for a refinement batch.
- `splits`: `{train: [...], calib: [...], dev: [...]}`, salt, fractions, partition hash.
- `content_hash`: hash over provenance, rights, rows and split record.

### `ChildRun`

- `child_run_id`: deterministic id from `sha256_obj({parent_run_identity, batch_id, plan_hash,
  refit config, seed})[:16]`; same inputs/seed give the same id.
- `parent_run_identity`, `parent_path` (reference only; never written).
- `inherited_rights`: the MOST RESTRICTED rights tag of all inputs (parent run rights and every
  refinement batch used): `research_only` dominates `cleared`; if any tag is missing/unknown the
  result is `research_only`.
- `dataset_licence_id`: the dataset licence id recorded in `RUN.json` (string, mandatory; unknown
  becomes `research_only` for inherited rights).
- `batches`: list of batch ids + content hashes + split partition hashes.
- `plan`: allowed refit switches (`calibrator`, `openset`, `class_stats`, `heads` default
  `False`), seed, reference-set identity/hash, margins file hash, and the `pool_parent` switch
  (default `True`; see "Forgetting" below).
- `diff`: structured diff against the parent: only the refit artifact paths, config switches and
  data hashes that changed; the parent's config and all frozen artifacts are listed as unchanged.
- `status`: `planned` -> `running` -> `refit_complete` -> `promoted` or `rejected` or
  `rolled_back`; partial/failed states never promote.
- Reliability status of a promoted child: `UNVALIDATED`.  The parent's G3 certificate does not
  carry over (its scope is the final test, which a refinement never reads).  `RUN.json` states
  this in plain words and `promote` copies no certificate and no gate result.  The parent
  certificate stays on the parent.
- `control_plane_note`: pointer to promotion/rollback audit notes (not evidence).

### `PromotionDecision`

- `child_run_id`, `parent_run_identity`, decision (`promoted` | `rejected`).
- `reference_set_id` and hash (frozen before the refinement run; see below).
- `margins_spec_sha256` and source name; missing or unverifiable margins => rejected, fail closed.
- `metrics`: per metric, parent mean, child mean, paired difference, cluster-bootstrap CI
  lower/upper from `paired_cluster_bootstrap_diff`, margin, `non_inferior` boolean.
- `passed`: all required non-inferiority checks pass (`ci_low >= -margin` for each metric in the
  prereg file). No thresholds are invented here; margins come only from the margin file.
- `reasons`: failed metrics / missing inputs; `timestamp`, `who`.
- Written atomically to the child (`decisions/promotion.json`) and appended as a control-plane
  note to the control-root audit log. It is not a gate result and not evidence.

## Frozen reference set and margins

- The reference set has TWO parts, both from the frozen margins file, both evaluated for parent
  and child on the SAME rows:
  1. **No-regression check**: the parent's DEV rows (an optimistic baseline for the parent).
  2. **Adaptation check**: the new batch's DEV rows.
  Both sets and both margins come from the frozen margins file; a missing or changed file refuses
  promotion.  The sealed TEST partition is never part of either set.
- The margin prereg FILE is supplied by the operator/Claude (it is an input). Its bytes and
  SHA-256 are recorded in the child before any refit; changing it later refuses promotion. If the
  file is absent, malformed or its hash differs, promotion is denied.  Changing the margins file
  after `plan` refuses promotion.
- `pool_parent` (default `True`): a calibrator or open-set reference refit pools the parent's
  non-sealed CALIB rows with the new CALIB rows so it does not forget the old distribution.  The
  switch and the row counts are recorded in `refinement.json`.
- Drift reports reuse `fit_shift_detector` (feature-statistics shift) plus a confidence-histogram
  shift statistic; they only write `recommendation: "consider_refinement"` or `"no_recommendation"`
  and never start a child.

## Child run directory layout

The parent run directory is NEVER modified. Child runs live in a sibling control tree:

```
<parent_run_dir>.refinements/            # control root (sibling, configurable)
  registry.json                          # active child pointer per parent identity + history
  LOCK                                   # atomic O_EXCL lock for run/promote/rollback
  audit.jsonl                            # control-plane notes only (not evidence)
  <child_run_id>/
    RUN.json                             # ChildRun metadata: parent link, rights, diff, status
    refinement.json                      # plan, batches, hashes, refit switches
    run_config.json                      # child config copy (parent config is never edited)
    batches/<batch_id>/batch.json        # RefinementBatch metadata + split record
    reference/reference_set.json         # frozen reference ids + hash (read-only)
    prereg/margins.json                  # copy of the operator margin file
    prereg/MARGINS_FROZEN.json           # sha256, time, who
    refit/                               # only allowed refit artifacts (new calibrator,
                                         # openset refs/thresholds, class stats, optional heads)
    stages/                              # child manifests/artifacts (resume-safe)
    decisions/promotion.json             # last PromotionDecision
    _tmp/                                # staging; incomplete artifacts never used
```

- `registry.json` maps `parent_run_identity` -> `active_child_id` (or `null` = parent) and keeps
  the append-only history. Rollback sets the pointer to `null` and appends an audit note; it does
  not delete the child and does not touch the parent directory.  Loading defaults to the parent:
  `RHANSystem.from_run(...)` keeps loading the parent unless `use_refinement=True` is passed
  explicitly.  A run with an active child still loads the parent by default (tested).  The
  registry pointer does not change default behaviour.
- The `O_EXCL` lock stores pid, host and time in the lock file and is never broken automatically.
  `rhan refine unlock --force` records an audit note before removing it.  Windows path rules are
  covered by tests.
- Promotion writes nothing to the parent's `prereg/` or gate results.  A crash between "pointer
  written" and "audit appended" leaves a state that `rollback` can still fix.
- All writes use atomic temp-file + replace (`atomic_write_text` / rename); a crash leaves either
  the old state or a complete new file. `_tmp` artifacts are ignored on resume.
- Parent bytes are verified unchanged (tree hash before/after) as a test and as a runtime check
  before promotion.

## CLI sketch (`rhan refine ...`)

The whole parser lives in `rhan/refinement/cli.py` as `main(argv)` plus `register(subparsers)`;
`rhan/orchestration/cli.py` is not edited except for one dispatch line by the reviewer.

Parser extension sketch:

- `rhan refine plan --parent <run_dir> --batch <batch_spec> [--rights cleared|research_only]
  [--margins <file>] [--reference <spec>] [--set refine.heads=false]`
  Validates batch provenance/rights/hashes, refuses parent sealed TEST overlap, computes the new
  split and the parent diff, writes a planned child under the control root. Does not refit.
  If `--margins`/reference are missing, planning can still describe the batch but marks the child
  `not promotable`.
- `rhan refine run --parent <run_dir> --child <child_id> [--resume]`
  Acquires control LOCK, copies reference/margins bundle, runs only allowed refits on new
  TRAIN/CALIB (heads only if explicitly enabled), writes refit artifacts atomically, evaluates
  parent vs child on the frozen reference set for the promotion record, writes manifests. On an
  interrupted run, `--resume` continues from completed steps; partial children never promote.
- `rhan refine promote --parent <run_dir> --child <child_id>`
  Acquires LOCK, verifies child complete, parent unchanged, margins hash unchanged, reference
  check passed, then sets the active child pointer and appends the control-plane note. Refuses
  if the check fails or margins are missing.
- `rhan refine rollback --parent <run_dir>`
  Acquires LOCK, sets the active pointer back to the parent (`null`), appends a control-plane
  note. One command; parent run bytes stay unchanged.

Default control root is `Path(parent).with_name(Path(parent).name + ".refinements")`;
`--control-root` overrides it.

## Reuse points (existing code, no reimplementation)

- Run identity and config: `rhan/core/config.py` (`BaseConfig.to_dict/from_dict/identity_hash`),
  `rhan/orchestration/configs.py` (`RunConfig.identity_hash()`, unchanged default
  `11b15c29bc4016d4`).
- Run layout and status: `rhan/orchestration/context.py` (`RunLayout` read-only access to parent
  manifests, `StageStatus` for child steps).
- Splits: `rhan/datasets/splits.py` (`stratified_partition`, `indices_for`, `check_disjoint`,
  `partition_hash`) and parent `splits.json` roles.
- Calibrators: `rhan/reliability/calibrators.py` (`CalibrationData`, `TemperatureScaler`,
  `VectorScaler`, `calibrator_to_dict/from_dict`).
- Open set: `rhan/reliability/openset.py` (`fit_detector`, `OpenSetModel`,
  `select_threshold_leave_class_out`, `OpenSetDetector`).
- Drift monitors: `rhan/reliability/shift.py` (`fit_shift_detector`, `ShiftDetector`,
  `calibrate_threshold`, `flag`) plus confidence-histogram statistic.
- Paired test: `rhan/evaluation/stats.py` (`paired_cluster_bootstrap_diff`,
  `cluster_bootstrap_ci`), resampling whole sequences.
- Prereg-style freezing: `rhan/orchestration/prereg.py` patterns (`atomic_write_text`, SHA-256
  record, verify) for the margin file inside the child; parent `prereg/` is never written.
- Hashing/IO: `rhan/core/hashing.py` (`sha256_obj`, `sha256_file`, `atomic_write_text`).
- Optional head refit: `rhan/reliability/evidential.py` / `rhan/training/` trainers, only when
  `refine.heads=true`; default OFF. No encoder or world-model weights are ever refit.

## Failure modes

- **Partial runs**: child manifests mark incomplete steps; `_tmp` ignored; `--resume` continues;
  incomplete child is refused by promote; parent untouched.
- **Two refinements in parallel**: control `LOCK` (`O_CREAT|O_EXCL`) refuses a second run/promote
  for the same parent; a second `plan` may only create a separate planned child, never mutate an
  active one; promote requires no active child unless explicitly replacing with a new decision.
- **Rights tags mixing**: child inherits the MOST RESTRICTED tag of parent + all input batches
  (`research_only` wins; missing/unknown fails closed to `research_only`); recorded in
  `RUN.json`, never downgraded.
- **Sealed TEST leakage**: any batch row/image hash/sequence in the parent sealed TEST causes
  refusal before any refit; tests use tripwire arrays so reading sealed TEST raises.
- **Missing/bad inputs**: missing margins, malformed margins, wrong hash, corrupt batch, missing
  parent manifest => refusal/failed child, never silent promotion.
- **Interrupted promote/rollback**: atomic pointer write + audit append; either old or new
  pointer, never half-written.
- **Drift recommendations**: advisory only; no automatic trigger or schedule (out of scope).

## Tests (write first, after approval)

Under `tests/synthetic/test_w10_refine.py` unless split:

1. Parent bytes unchanged: tree hash of the parent run directory before and after plan/run/
   promote/rollback is identical.
2. Child records `parent_run_identity` and parent link; config diff lists only refit changes.
3. Sealed TEST tripwire: sealed TEST indices never appear in any refit input (tripwire array
   raises if read).
4. Rights tag inheritance: parent/batch combinations produce the most restricted tag
   (`research_only` dominates; missing tag fails closed).
5. Promotion denied when the paired non-inferiority check fails or margins are missing/changed.
6. Promotion passes on a synthetic non-inferior child and writes a control-plane note, not
   evidence.
7. Rollback restores the parent pointer in one command; child record remains auditable.
8. Resume of an interrupted refinement completes deterministically; partial child cannot promote.
9. Parallel lock refuses two concurrent refinements for one parent.
10. Determinism: same batch/plan/seed => same child id and same refit artifact hashes.
11. Default run identity hash unchanged (`11b15c29bc4016d4`).

No real data, real weights or network in tests; all fixtures are synthetic.

## Answers to the open questions (approved)

1. Control root default is the sibling `<parent>.refinements/` so the parent directory is never
   touched.  Accepted.
2. Reference set: parent DEV rows (no-regression check) plus the new batch's DEV rows
   (adaptation check), both from the frozen margins file.  Accepted.
3. Two rights tags (`cleared`, `research_only`); missing/unknown becomes `research_only`.
   The dataset licence id is also recorded in `RUN.json`.  Accepted.
4. Optional head refit defaults OFF.  When ON, only existing heads with existing trainers are
   refit (no encoder or world-model training), and the refit artifact hashes are recorded.
   Accepted.

## Extra tests added to the list (approved)

12. Margins file changed after `plan` -> promote refused.
13. Promotion writes nothing to the parent's `prereg/` or gate results.
14. A crash between "pointer written" and "audit appended" leaves a state that `rollback` can
    still fix.
