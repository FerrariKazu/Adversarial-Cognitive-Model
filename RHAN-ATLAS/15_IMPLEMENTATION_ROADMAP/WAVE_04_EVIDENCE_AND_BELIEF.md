# Wave 4 — Evidence and Belief Intelligence

**Status:** PLANNING TARGET · **Version:** 1.0

## Deliverables

- Factor application with applied-id ledger.
- Dependence groups (exact/acquisition/source/unknown).
- Reliability estimates from valid outcomes only.
- Conflict detection and retention.
- FL-RBPF integration with factors; sensitivity bands.
- Belief revision and replay.

## Prerequisites

Waves 1–3.

## Tests

P-04..P-06; V-02..V-06; I-02, I-06, I-07.

## Acceptance

G6 synthetic: factor→posterior→conflict→decision with audit; unknown dependence
band reported; no double count.

## Rollback

Disable dependence grouping and run independent-factor sensitivity; the
structural duplicate/neutral guarantees remain.
