# Historical Findings

**Status:** HISTORICAL · **Version:** 1.1 · **Date:** 2026-11-26

This file is a trace index, not a reinterpretation. Every number was read from the
named package. Where a result is negative, it stays negative.

| Finding | Status | Consequence for the blueprint |
|---|---|---|
| Stage 1C RHAN vs mean-feature LR: −0.0167, CI [−0.0433,+0.0067], p=0.194 | Negative | Do not claim recurrence superiority; use mean-feature as baseline |
| V2 structured architectures vs mean-feature LR | Null/harmful | Do not build a learned evidence core |
| V3 belief supervision | Not established | Belief supervision is PROVISIONAL |
| V3.1 exact duplicate invariance TV 0.00000 | Mechanically verified | Reuse structural contract |
| V3.1 verified-untrusted TV 0.00000 | Mechanically verified | Reuse certificate contract |
| V3.1 grouping hc CE 0.583→0.460 | Development improvement | Provenance grouping is conditional, not general |
| V3.1 K=2 mixture | Rejected | No learned mixture in the core |
| Visual validity ICC 0.120 → −0.060 after controls | Weak/vanishes | Do not build dependence detection from sequence signal |
| Visual validity duplicate injection TV 0.0076→0.0000 | Mechanically verified | Exact canonicalisation transfers |
| Visual validity order invariance 1.5e-8 | Verified | Preserve canonical batch order |
| Filename/annotation mismatch 18.4% | Data fact | Never trust filenames |
| Pose only banana 378/1145; camera_name null | Data fact | No camera/session dependence claims |
| Stage 1D | Conditional, not run | No confirmatory claim |
| M2 | Non-confirmatory; primary condition incomplete | No confirmatory claim |
| Stage 1C certified near-duplicate handling | **NOT TESTED** | ADR-015; do not infer evidence for or against it |
| Forge 1 pp non-inferiority power result ≈1,300 sequences | **REPORTED / UNVERIFIED** | ADR-014; conditional on missing assumptions, not a universal requirement |

## Rule

A blueprint statement that cites a historical finding must cite the package and
file; a statement without a citation is a design decision, not a result. A
**REPORTED / UNVERIFIED** entry has no located primary calculation and may not be
presented as independently verified. A **NOT TESTED** entry is a coverage boundary,
not a negative experimental result.
