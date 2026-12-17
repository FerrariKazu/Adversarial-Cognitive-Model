# Versioning and Integrity

**Status:** NORMATIVE · **Version:** 1.0

## Version domains

`schema_version`, `ontology_version`, `encoder_version`, `factor_version`,
`calibration_version`, `transition_version`, `scm_version`, `config_hash`,
`checkpoint_id` (content-addressed).

## Compatibility

- Major mismatch: reject.
- Minor mismatch: accept, preserve unknown fields, log a warning.
- Model artifact must declare compatible schema versions.
- A calibration artifact is tied to its factor version.

## Integrity

- SHA-256 manifests for every artifact and for this blueprint.
- Atomic writes.
- Chain hashes for audit.
- Checkpoint content hash includes arrays and header.
- No "latest" dependency for replay; exact ids only.

## Change control

A change to mathematics, interfaces, or claims requires:
1. an ADR,
2. a schema/version bump where applicable,
3. a regression test,
4. an update to `IMPLEMENTATION_STATUS.md`,
5. a new manifest.
