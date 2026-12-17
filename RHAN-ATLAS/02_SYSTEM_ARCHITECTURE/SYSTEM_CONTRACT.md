# System Contract

**Status:** NORMATIVE · **Version:** 1.0

## Ownership rules

| State | Sole writer | Readers |
|---|---|---|
| Observation records | SS2 | SS1, SS3, SS4, SS13 |
| Canonical observation set | SS2 | SS3, SS4, SS5, SS11 |
| Entity hypotheses / assignment | SS7 (inside particles) | SS8, SS11, SS13 |
| Authoritative posterior | SS7 | all via versioned snapshots |
| Evidence factors | SS4 | SS5, SS7 |
| Dependence records | SS5 | SS6, SS7 |
| Reliability estimates | SS6 | SS4, SS7, SS11 |
| World predictions | SS8 | SS9, SS11 |
| Decisions | SS11 | SS12, SS13 |
| Audit entries | SS13 | replay tooling |

No component may mutate another component's state in place. Every cross-component
hand-off is an immutable typed record plus a schema version.

## Invariants

1. `ObservationRecord` is immutable after commit.
2. `CanonicalObservation` references exactly one committed observation and one
   acquisition identity.
3. Only SS7 changes `BeliefSnapshot.version`; version increases monotonically.
4. A factor is applied at most once per posterior version; applied factor IDs are
   in the audit ledger.
5. A boundary checkpoint is a normalized forward posterior; it is never multiplied
   into the posterior as evidence.
6. `Decision` records the belief version, inference status, and budget state they
   were computed against.
7. Any output whose inference status is `INCOMPLETE` must say so.
8. Unknown provenance is represented as `null` + `dependence_unknown=true`, never
   as a fabricated sequence id.
9. A computation result may not create an `ObservationRecord`.
10. A deleted memory record may not re-enter as a new independent witness.

## Interface direction

`contracts → observation → perception → evidence → inference → belief → world →
adaptive → decision → memory → audit`. Lower layers never import higher layers.
`config`, `serialization` and `audit` are shared leaves.
