# ADR-014 — Statistical Power and Non-Inferiority Planning

**Status:** Accepted as a research-design decision
**Authority class:** Research-design decision; not normative architecture
**Evidence status:** **REPORTED / UNVERIFIED**
**Date:** 2026-11-26

## Context

The separate Forge research line reports that a **1-percentage-point
non-inferiority margin requires approximately 1,300 independent source
sequences** under its planning assumptions. The Forge calculation and its source
artifact were not present in this worktree. The supplied Forge source path,
`legacy/stage1cd/FINDINGS.md`, was also absent.

This ADR records the reported result without promoting it to a verified sample-size
requirement and without reconstructing missing assumptions from the rounded value.

## Recorded claim

| Item | Recorded value | Status |
|---|---|---|
| Non-inferiority margin | 1 percentage point | Reported |
| Required independent sequences | approximately 1,300 | Reported, rounded |
| Independent sampling unit | source sequence, not frame | Reported; consistent with Stage 1D design records |
| Calculation source | Forge power analysis | **NOT LOCATED** |
| Calculation version | unknown | **NOT LOCATED** |
| Reproduction status | not reproduced | **UNVERIFIED** |

Approximately 1,300 is conditional on the assumptions used by the Forge analysis.
It is not a universal requirement for every RHAN experiment and is not an
architectural performance constraint.

## Assumptions that were not recoverable

The following values are required to reproduce a sample-size calculation. None may
be inferred from the approximate result.

| Planning input | Value in the located record | Status |
|---|---|---|
| Significance level | not documented | **NOT LOCATED** |
| Target statistical power | not documented | **NOT LOCATED** |
| True difference under the planning alternative | not documented | **NOT LOCATED** |
| Sequence-level variance or discordance | not documented | **NOT LOCATED** |
| Paired or independent design | not documented | **NOT LOCATED** |
| Statistical test or interval procedure | not documented | **NOT LOCATED** |
| Allocation assumptions | not documented | **NOT LOCATED** |
| Clustering or repeated-observation adjustment | not documented | **NOT LOCATED** |
| Exclusion rule | not documented | **NOT LOCATED** |
| Exact sample-size equation and intermediate values | not documented | **NOT LOCATED** |

No equation is attributed to Forge in this ADR. In particular, the McNemar
calculation in `research/stage1d_preregistration_v1/power_and_sample_size_analysis.md`
is a **local Stage 1D calculation**, not a recovered Forge calculation, and is not
substituted for it.

## Local cross-check and unresolved discrepancy

The local Stage 1D planning record gives different values:

| Local calculation | Required sequences |
|---|---:|
| 1 pp effect, discordance 0.03, 80% power | 2,352 |
| 1 pp effect, discordance 0.10, 80% power | 7,847 |
| 1 pp effect, discordance 0.15, 80% power | 11,771 |
| 1 pp effect, discordance 0.20, 80% power | 15,695 |
| 3 pp effect, discordance 0.15, 80% power | 1,306 |

Source: `research/stage1d_preregistration_v1/power_and_sample_size_analysis.md`
and `research/stage1d_preregistration_closure_v1/final_power_calculations.csv`.

The local 1 pp values do not reproduce “approximately 1,300.” The local value
1,306 is for a **3 pp** effect at discordance 0.15. That numerical coincidence is
not evidence that Forge intended a 3 pp effect; the Forge calculation is absent.
The discrepancy remains unresolved until the original Forge artifact is supplied.

## Decision

1. Use the **independent source sequence** as the sampling unit. Frames, derived
   conditions, and training seeds are not independent experimental units.
2. Treat a non-inferiority margin as a **predeclared scientific criterion**. It may
   not be selected or relaxed after outcomes are observed.
3. Treat approximately 1,300 as a **reported planning input**, not a verified
   result and not a permanent architectural constraint.
4. Before a confirmatory experiment, freeze a calculation containing every planning
   input in the table above, the exact procedure, and the calculation version. If
   the endpoint, variance, dependence structure, allocation, or analysis changes,
   perform a new calculation.
5. Do not report the experiment as adequately powered solely because its sample
   size is near 1,300.

## Consequences

- The ADR improves planning discipline without changing inference behavior.
- The numerical result remains unverified and cannot support a confirmatory claim.
- A future reproduction may upgrade the evidence status from **REPORTED /
  UNVERIFIED** to **VERIFIED**; it must cite the original calculation artifact.

## Rejected alternatives

- Presenting 1,300 as a universal sample-size requirement.
- Inferring alpha, power, discordance, or design from the rounded sample size.
- Replacing the missing Forge calculation with the local Stage 1D McNemar table.
- Allowing a non-inferiority margin to be changed after seeing results.
- Treating this research-design ADR as a normative change to the FL-RBPF or its
  runtime budgets.

## Provenance and open issue

- Integration request: Forge power-analysis finding, 2026-11-26.
- Forge calculation artifact: **not located**.
- Original Forge worktree and `legacy/stage1cd/FINDINGS.md`: **not located**.
- Related source-authority gap: U-01 remains **OPEN**.
- Related traceability gap: `17_RESEARCH_TRACEABILITY/LEGACY_STAGE1CD_SOURCE_NOTE.md`.
