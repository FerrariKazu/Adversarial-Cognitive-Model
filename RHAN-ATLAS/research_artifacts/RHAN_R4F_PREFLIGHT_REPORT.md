# RHAN-ATLAS — R4f Preflight Report

Generated: 2026-12-02. Stage: R4f pre-flight.

## Verdict: NOT READY for full experiment

All preflight deliverables A–E are complete. Full experiment readiness is blocked
by population acquisition (B1, B2) and assessment gaps (B4, B5). See
`RHAN_R4F_READINESS_ASSESSMENT.json`.

## Deliverables produced

- `RHAN_R4F_OBJECT_IDENTITY_VALIDATION.json` + `_REPORT.md`
- `RHAN_R4F_PARTITION_PROPOSAL.json`
- `RHAN_R4F_EVIDENCE_MEMORY_SPECIFICATION_V2.md`
- `RHAN_R4F_EVALUATION_CRITERIA_V2.json`
- `RHAN_R4F_IMPLEMENTATION_TEST_REPORT.json` (12/12 pass)
- `RHAN_R4F_READINESS_ASSESSMENT.json`
- `RHAN_R4F_PREFLIGHT_REPORT.md` (this file)

## V1 documentation discrepancy corrected

`RHAN_R4F_EVIDENCE_MEMORY_SPECIFICATION.md` (V1) stated no implementation
exists. V2 records the implementation in `scripts/r4f_models.py` (SHA-256
6c4bcde28f539707b3678b43b62ed358893dc9a873d7780946fec53ba350c233) and
its smoke test. V1 preserved as historical record.

## Key findings

- CO3D exposes no physical-instance id; first-token is a subset grouping,
  strongly suspected same object within subset, unknown identity across subsets.
- bowl: 2 first-token groups for 15 sequences (inherited defect); 9 effective
  independent objects per content audit.
- Replication partition compromised (first-token overlap in every category).
- Evidence memory V2 uses an immutable store + mutable retrieval/consolidation
  layer; no feature-norm reliability; all evidence retained within G glimpses.
- 12 implementation tests pass (records unchanged, provenance, summaries,
  multi-target retrieval, contradictions, capacity, overflow audit, coords,
  masks, reproducibility, no leakage, gradients).

## Blockers before full experiment

B1 fresh model-selection population; B2 replacement replication population;
B3 acquisition receipt update; B4 genuine contradiction assessment (or reduced
claim); B5 resource measurement.

## Boundaries honoured

R3c, ADR-016, Option B, S-02/S-09, G5 thresholds, historical R4 results
preserved. No detector, no holdout access, no H-7/H-8, no confirmatory G5,
no Git commits, sealed replication untouched.