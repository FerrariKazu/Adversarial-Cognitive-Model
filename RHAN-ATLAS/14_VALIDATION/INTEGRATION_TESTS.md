# Integration Tests

**Status:** NORMATIVE · **Version:** 1.0

| ID | Test | Setup | Expected |
|---|---|---|---|
| I-01 | RGB → factor | one CO3D frame | typed factors with provenance, no posterior |
| I-02 | Factor → filter | synthetic epoch | belief version advances once |
| I-03 | Duplicate in pipeline | duplicate upload | no new factor; prediction unchanged |
| I-04 | Missing provenance | user upload | fallback path; no fabricated id |
| I-05 | Add/remove observation | workspace | recompute matches fresh run |
| I-06 | Conflict retention | contradictory pair | conflict record; no forced confidence |
| I-07 | Decision abstention | high conflict | abstained=true with reason |
| I-08 | Budget exhaustion | 4 refinements requested | third applied, fourth blocked, visible |
| I-09 | Audit replay | episode | same belief/decision hash |
| I-10 | Checkpoint restore | kill/restart | resumes without double count |
| I-11 | Schema rejection | bad version | rejected, no state change |
| I-12 | Failure injection | corrupt checkpoint | `CHECKPOINT_CORRUPT`, parent used |

## Test data

Synthetic first; real CO3D only for the permitted development split. Stage 1C test
and Stage 1D confirmatory data are excluded.
