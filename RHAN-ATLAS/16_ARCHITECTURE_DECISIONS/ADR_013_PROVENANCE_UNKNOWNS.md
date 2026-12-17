# ADR-013 — Missing Provenance Is Unknown, Not Frame-Mean

**Status:** Accepted

## Context

CO3D has no camera identity and 18.4% of filenames disagree with annotation frame
numbers. Fabricating provenance would create false groups. The earlier frame-mean
fallback is not supported and is removed.

## Decision

Missing provenance yields `provenance_group=null`, `trusted_provenance=false`, and
`dependence=unknown`. No frame-mean aggregation is performed. Unknown dependence
is handled by the sensitivity model set in ADR-009.

## Consequences

- No authoritative independent posterior is produced from missing provenance.
- Sensitivity across the dependence model set must be reported or abstained.
- User uploads never receive a sequence id.

## Rejected alternatives

Frame-mean aggregation; infer sequence from filename; cluster by similarity; drop
the observation.
