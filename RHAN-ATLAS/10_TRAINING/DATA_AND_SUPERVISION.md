# Data and Supervision

**Status:** NORMATIVE · **Version:** 1.0

## Dataset manifest

```
DatasetManifest {
  dataset_id, version, source, license,
  sequences: [{sequence_id, category, split, time_range, n_frames,
               annotation_source, pose_available, camera_id}],
  exclusions: [{sequence_id, reason}],
  content_hashes: {...},
  created_at, schema_version
}
```

## Provenance

- Annotation provenance is recorded per field (category, box, mask, frame id).
- Filename-derived frame ids are untrusted.
- CO3D provides object-centric sequences and category labels; it does **not**
  provide camera identity (`camera_name` null) or dense multi-object tracks. Do
  not assume labels it lacks.
- Synthetic data is labelled synthetic and never mixed into a real-data
  confirmatory claim.

## Splits

- Sequence-disjoint train/validation/test.
- Time-disjoint where temporal generalization is claimed.
- Stage 1C test partition is exposed and excluded from confirmatory use.
- Stage 1D confirmatory data is not accessed by this blueprint.

## Duplicates

Compute canonical content hashes before splitting. Exact duplicates are kept in
one split; near duplicates are reported and handled by grouped splitting.

## Supervision targets

| Target | Source | Valid? |
|---|---|---|
| Category | CO3D sequence category | yes |
| Box/mask | CO3D annotations / constructed masks | yes where present |
| Visibility | controlled occlusion construction | synthetic only |
| Reliability | train outcomes for fitting; validation outcomes for calibration; test outcomes for final evaluation only | yes with the three-phase protocol |
| Dependence | verified joint-outcome labels or controlled joint perturbation; provenance certificate is an inclusion criterion, not a label | only with a valid joint-outcome design |
| Reference posterior | exact enumeration on small synthetic problems | yes |
| Causal effect | intervention experiment | only with design |

No target is manufactured from a reference model's error.

## Reliability three-phase protocol

```
fit:        train sequences only
calibrate:  validation sequences only; freeze calibration artifact + hash
evaluate:   held-out test sequences once; no calibration, no threshold tuning
```

The test split is not opened until the calibration artifact is frozen. Provenance
certificates are never used as outcome labels. A reference model's error is not a
reliability label.

## Association supervision

`L_assoc` requires a global assignment target per training example, not only
pairwise same/different labels. Pairwise labels may be used for `L_assoc_aux`, but
they do not define the global assignment or the reported association posterior.
