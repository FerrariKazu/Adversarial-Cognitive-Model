# Provenance Trace

**Status:** NORMATIVE · **Version:** 1.0

## Trace from decision to pixels

```
decision_id
 → belief_version
 → applied factor ids
 → evidence group ids
 → dependence records
 → observation ids
 → acquisition ids / payload hashes
 → source/sensor/session
```

Every arrow is a stored reference; no step is reconstructed by guessing.

## Questions the trace must answer

- Which observations supported this decision?
- Which were exact duplicates and therefore excluded?
- Which factors were neutral, and under which certificate?
- Which dependence assumptions were used?
- Which model/calibration versions were active?
- Was inference complete, and what was the tail bound?
- Which conflicts were retained?
- Was a computation refinement used, and did it replace or add a factor?
- Was a sensing request made, and what observation did it produce?

## Unknown provenance

If `provenance_group=null`, the trace shows `provenance=unknown` and the fallback
path. It never displays a fabricated sequence id.

## User-facing explanation

Generated from the trace and constrained to the recorded facts. Any sentence
without a record reference is omitted. The explanation is labeled
`EXPLANATION_FROM_AUDIT`, not "the model's reasoning".
