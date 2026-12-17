# G5 Quarantine and Contamination Report — `12_104_640`

**Status:** FINDING RECORDED — **HISTORICAL ARTIFACTS UNCHANGED** · **G5 NOT RUN** ·
**G4 FAIL (unchanged)** · **U-01 OPEN** · **Wave 4 BLOCKED** · **ADR-016 PROPOSED**
**Date:** 2026-11-27
**Scope:** the sequence excluded from Stage 1C for near-duplication, its record in the Stage 1D
pilot, and the enforcement added so it cannot be included again.

This report does not rewrite, delete or supersede any historical manifest. It describes what
happened, what it means for the evidence already produced, and what now blocks recurrence. The
machine-readable registry is `14_VALIDATION/G5_QUARANTINE_REGISTRY.json` (root
`2f23afcfa575944964950395c3c8b246c3f0f8c11c919defcceb7d519a387afd`).

---

## 1. Why the sequence was quarantined

Stage 1C pre-acquisition duplicate screening found that `12_104_640` (category `apple`) is a
near-identical capture of `12_108_643`, which is a Stage 1C **training** sequence:

| Evidence | Value |
|---|---|
| Frame correspondence | `12_108_643` frame 1 ↔ `12_104_640` frame 1; frame 55 ↔ frame 55 |
| dHash distance | 0 and 1 (identical / one bit) |
| pHash distance | 0 and 2 |
| Pixel MSE | 7.42 and 11.29 |
| Adjudication | same object, same capture session, different download |

Sources: `research/stage1c_final_readiness_v1/near_duplicate_final.csv`,
`research/stage1c_post_acquisition_closeout_v1/cross_partition_register.csv`,
`.../cross_partition_adjudication.md`.

The Stage 1C disposition was correct: the sequence was dropped **before** the 3,866-member
acquisition was frozen, so the Stage 1C final manifest contains 0 rows for it and the acquisition
manifest contains 0 rows for it. This part of the record is clean.

## 2. Where it reappeared

The sequence was never removed from the two earlier or later records that also contain it:

| Record | Rows | Role there | Status |
|---|---|---|---|
| `research/stage1b_evidence_integration_v1/STAGE1B_ACQUISITION_MANIFEST.json` | 8 frames (1, 29, 55, 88, 113, 146, 172, 200) | **validation** | unchanged |
| `research/stage1c_preflight_v1/stage1c_split_manifest.json` | listed with 4 planned frames | planned validation exclusion | unchanged; 0 acquired |
| `research/stage1c_preflight_v1/stage1c_dataset_manifest.json` | lists the sequence as sampled with `artifacts/candidate_features.npz` | pre-acquisition snapshot | **stale relative to the frozen manifest** |
| `research/stage1d_m2_expanded_pilot_execution_v1/pilot_sequence_manifest.csv` | 8 frames | `pilot` (`role=dev`) | unchanged |
| `research/stage1d_m2_expanded_pilot_execution_v1/pilot_predictions.csv` | 24 rows (8 models × 3 seeds) inside the 12,000-row output | frozen-checkpoint inference | unchanged |

No feature cache or model artifact was fitted on the pilot rows: the pilot ran frozen Stage 1C
checkpoints under diagnostic inference only. The derived exposure is therefore *predictions*, not
trained weights, for this sequence.

## 3. Violation or documented exception?

**Violation of the pilot's own record; there is no documented exception.**

- `pilot_authorization_record.md` lists under **Explicitly not authorized**: *"Reuse of any Stage
  1C source sequence, including the Stage 1C test partition."* `12_104_640` was a Stage 1C source
  sequence (it appears in `stage1c_split_manifest.json`); it was excluded from Stage 1C for
  contamination, and then used in the pilot. The reuse is therefore inside the prohibited class.
- The pilot did **not** reuse the 499 acquired Stage 1C sequences: the audited overlap between the
  Stage 1C and pilot partitions is 0. This case is the single planned-1C sequence that reached the
  pilot after being excluded (ledger overlap stage1b∩pilot = 1, and that one sequence is
  `12_104_640`).
- `pilot_exceptions.csv` contains 161 rows, **all** of class `archive_resolution`
  (`detail=member_rows_0`, i.e. archive layout mismatches). There is no sequence-level exception,
  for this sequence or any other.
- No instrument anywhere authorizes re-admitting a quarantined sequence to a later manifest.

The failure mechanism is **non-propagation plus an ID-only selection rule**: the Stage 1C exclusion
was applied inside the Stage 1C builder only. The pilot sampled its 500 sequences from a manifest
keyed by sequence ID, and an ID that had been dropped downstream was still present upstream.

### 3.1 Aggravating finding: Stage 1B is internally contaminated

The same pair also straddles Stage 1B's own partitions: `12_108_643` is in Stage 1B **train** and
`12_104_640` is in Stage 1B **validation**. Because the frames are the same object/session, Stage
1B's validation partition already contained a near-duplicate of its own training data *before*
Stage 1C existed.

Consequences, stated conservatively:

1. Every Stage 1B validation number that includes `12_104_640` is a partially contaminated
   estimate. The direction and size of the bias are unknown and are not estimated here.
2. Stage 1B validation **cannot** be cited as clean model-selection evidence in any later document.
   This does not retroactively change Stage 1B's recorded conclusion; it restricts what may be
   reused.
3. No G5 design may use Stage 1B validation as a pilot or calibration source.

## 4. Second confirmed pair (for completeness)

`120_14058_28338` (orange, validation) is an overlapping capture of training sequence
`120_14053_27893` — same archive `orange_002.zip`, interleaved 8×8 frame matrix, dHash 0–7,
correlation up to 0.9988. It was excluded by amendment `VEA-2026-001`, and that exclusion *did*
propagate: 0 rows in the frozen manifest, and the sequence does not appear in the pilot. The
registry records it as quarantined as a matter of future-manifest hygiene, not because a violation
occurred.

The confirmed-leakage set is therefore exactly two sequences
(`cross_partition_summary.json: confirmed_leakage_sequences`), with **two distinct dispositions**:
one propagated, one not.

## 5. Effect on G5

None of the affected records is confirmatory material, and G5 remains unexecuted, so there is no G5
result to invalidate. The effects are:

| Consequence | Effect |
|---|---|
| Confirmatory holdout | `12_104_640` is DESIGN/EXPLORATORY forever; excluded from any holdout pool |
| Pilot reuse | the Stage 1D pilot's per-sequence rows for this sequence are flagged, not deleted |
| Stage 1B evidence | restricted (see §3.1); not a pilot or calibration source |
| Power analysis | the pilot's 12,000 rows cannot estimate AP50 variance in any case (classification only) |
| G5 pass/fail | no effect today; a G5 that reused this sequence would be contaminated |

## 6. Prevention (implemented, not just documented)

`rhan_atlas/data/exposure.py` now provides:

- `QuarantineRegistry` — append-only, refuses duplicate entries, content-addressed when serialised
  (`SHA-256` over the sorted entry list).
- `QuarantineRegistry.require_clear(sequence_ids, purpose=...)` — raises `PermissionError` naming
  the proposed manifest if any input is quarantined. There is deliberately **no override flag**: an
  exception must be a new, written, versioned instrument, not a call-site boolean.
- `SequenceExposure` — an exposed sequence reports `DEVELOPMENT_EXPLORATORY` unconditionally; it has
  no constructor path that yields `CONFIRMATORY_ELIGIBLE`.
- `confirmatory_eligibility(...)` — four independent conditions (no exposure, not quarantined,
  duplicate audit passed, holdout authorization recorded) with named blockers.

Tests: `tests/test_rhan_atlas_exposure_reconciliation.py` (14). The generated classification marks
both sequences `quarantined: true` and every one of the 1,019 sequences ineligible.

### 6.1 Residual gap

`require_clear` protects code paths that call it. Nothing in this repository can prevent a future
notebook from reading a CSV directly. Mitigations are procedural and are prerequisites in the
critical path: (a) the pilot and any later inference script must call `require_clear` before
building a manifest; (b) the custodian must verify the manifest's hash against a
quarantine-checked build; (c) the metaclass of record remains this registry, which a reviewer can
diff.

## 7. Disposition

| Item | Decision |
|---|---|
| Historical manifests and predictions | **preserved unchanged**; no silent rewrite |
| Stage 1C conclusion | unaffected (already excludes the sequence) |
| Stage 1B validation | **restricted**: contaminated, not reusable for selection/calibration |
| `12_104_640` future use | **forbidden** in any manifest |
| `120_14058_28338` future use | **forbidden** in any manifest |
| Exception | none granted; none implied |
| New artifacts | registry JSON, classification JSON, module, tests, this report |
