# ADR-015 — Stage 1C Certified Near-Duplicate Coverage Boundary

**Status:** Accepted as a research-evidence interpretation
**Authority class:** Historical experimental finding / research coverage; not normative architecture
**Evidence status:** **HISTORICAL — NEGATIVE COVERAGE FINDING**
**Date:** 2026-11-26

## Context

Stage 1C tested exact-duplicate invariance and performed dataset-level
near-duplicate leakage adjudication. It did **not** contain a certified
near-duplicate condition with an explicit certificate and defined preconditions.

This ADR records that evidence boundary. It does not reinterpret the Stage 1C
negative result and does not treat the absence of a condition as an architectural
rejection of near-duplicate handling.

## Decision

No claim may state or imply that Stage 1C tested certified near-duplicate
handling. The historical Stage 1C result remains unchanged. Certified
near-duplicate effectiveness remains **UNTESTED**.

## Condition-by-condition record

| Condition | What Stage 1C actually did | What it can support |
|---|---|---|
| Exact duplicates | Repeated the first frame in the controlled `exact_repeat` condition; ran invariant tests for exact-duplicate stability. | Exact-duplicate invariance under the Stage 1C implementation and tested conditions. |
| Ordinary visual near-duplicates | Performed dHash/sequence-overlap adjudication to detect cross-partition leakage; the model's near-duplicate weighting was a fixed cosine heuristic. | Dataset leakage findings and descriptive behavior of that heuristic; not a validated dependence model. |
| Certified near-duplicates | **Not constructed.** No explicit certificate, certificate preconditions, validated shared cause, or certified joint likelihood was applied as an inference condition. | **No evidence for or against certified near-duplicate handling.** |

The Stage 1C claims register states the related limitation directly:
“Probabilistic dependence model — Not claimed; near-duplicate weighting is a fixed
cosine heuristic.” Source:
`research/stage1c_eval_amendment_v1/claims_and_limitations_register.md`.

A helper named `near_repeat` exists in
`src/stage1c/models/conditions.py`, but it selects a prefix of a sequence. Its name
does not establish certified near-duplicate semantics, and it is not treated here
as such a condition.

## What Stage 1C can support

- The frozen Stage 1C primary comparison was negative: RHAN did not outperform
  `mean_feature_lr` on the tested benchmark.
- Exact-duplicate invariance was mechanically verified under the Stage 1C
  preconditions.
- The fixed cosine near-duplicate heuristic was present, but was not a certified
  dependence model.
- Dataset-level near-duplicate leakage was found and adjudicated separately from
  inference effectiveness.

## What remains untested

- Whether a certified near-duplicate relation improves or harms inference.
- Whether an explicit certificate and its preconditions can be validated in
  practice.
- Whether certified near-duplicate handling changes calibration, selective risk,
  or decision quality.
- Whether results generalize beyond the Stage 1C dataset and protocol.

## Stage 1D boundary

Stage 1D design and M2 construction material may define exact-duplicate and
near-duplicate conditions for a different, non-confirmatory pilot. Those
conditions and any M2 observations are **not** transferred into Stage 1C and do
not retroactively satisfy the missing Stage 1C coverage.

M2 remains non-confirmatory and did not complete its primary condition or power
update. It is not evidence for certified near-duplicate handling.

## Consequence for ATLAS

The current ATLAS rule remains: near duplicates are a probabilistic relation only,
never exact identity, and never a deterministic collapse. ADR-015 is an evidence
boundary, not a rejection of that rule and not evidence that the rule works.

## Rejected alternatives

- Describing Stage 1C as having tested certified near-duplicates.
- Treating ordinary visual similarity or the cosine heuristic as a certificate.
- Reinterpreting the Stage 1C negative result as evidence against certified
  near-duplicate handling.
- Importing Stage 1D/M2 conditions or results into Stage 1C.
- Promoting this historical finding to normative architecture.

## Provenance and open issue

Local corroborating records:

- `research/stage1c_scientific_closeout_v1/README.md`
- `research/stage1c_scientific_closeout_v1/failure_analysis.md`
- `research/stage1c_scientific_closeout_v1/capability_evidence_register.md`
- `research/stage1c_eval_amendment_v1/claims_and_limitations_register.md`
- `src/stage1c/models/conditions.py`

The original Forge `legacy/stage1cd/FINDINGS.md` was **not located**. This ADR does
not quote or reconstruct it. The missing-source record is
`17_RESEARCH_TRACEABILITY/LEGACY_STAGE1CD_SOURCE_NOTE.md`.
