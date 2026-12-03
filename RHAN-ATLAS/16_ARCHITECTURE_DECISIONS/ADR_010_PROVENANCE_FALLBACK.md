# ADR-010 — Missing Provenance Falls Back to Frame-Mean Grouping

**Status:** Superseded by ADR-013

## Context

CO3D has no camera identity and 18.4% of filenames disagree with annotation frame
numbers. Fabricating provenance would create false groups.

## Decision

Superseded. Missing provenance → `provenance_group=null`, `trusted_provenance=false`,
and `dependence=unknown`. No frame-mean fallback is used. See ADR-013.

## Consequences

- The fallback cannot inflate confidence relative to the baseline.
- The UI must label it "dependence unknown".
- User uploads never receive a sequence id.

## Rejected alternatives

Infer sequence from filename (untrusted); cluster by similarity (not identity);
drop the observation (loses evidence).
