# Checkpoint and Model Registry

**Status:** NORMATIVE · **Version:** 1.0

## ModelArtifact

```
ModelArtifact {
  artifact_id, stage, version, created_at,
  files: [{path, sha256, bytes}],
  training_data_manifest, split,
  hyperparameters, seed,
  metrics: [{name, value, n, split}],
  calibration_version,
  compatible_schema_versions,
  parent_artifact_id,
  status: PROVISIONAL | VALIDATED | RETIRED
}
```

## Rules

- Content-addressed; no mutable "latest" pointer for a dependency.
- A stage references an exact artifact id.
- Retired artifacts remain readable for replay.
- A checkpoint without a data manifest and metrics cannot be `VALIDATED`.
- Rollback selects a previous artifact id explicitly.
- No checkpoint is downloaded or modified by this blueprint.
