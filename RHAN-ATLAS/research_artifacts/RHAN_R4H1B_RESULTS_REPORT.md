# R4h1b Results Report

## Status
No experiment was run.

## Reason
The population audit (`RHAN_R4H1B_POPULATION_AUDIT.json`) found 0 eligible sequences
out of 100 annotated banana reference sequences. Every candidate is either an exact
member of a previously exposed/consumed population (G5 exposure ledger, stage-1C
consumed mappings, committed acquisitions) or shares a first-token group with a
previously exposed population.

## Consequently
- No query episodes were constructed.
- No retrieval metrics (mAP/MRR, Recall@1, Recall@5) were computed.
- No paired bootstrap confidence intervals were estimated.
- No viewpoint/temporal separation statistics were produced for an evaluation population.

## What was verified
- The 100 banana sequences have official masks, timestamps, and camera poses.
- 15 first-token groups are represented; 14 overlap previously exposed populations;
  group `47` does not overlap any other R4 manifest's banana groups, but its 5 sequences
  are still exact members of the G5 exposure ledger.
- The evidence-memory implementation remains immutable and append-only (see R4h1 audit).

## Decision
See `RHAN_R4H1B_FINAL_DECISION.md`.
