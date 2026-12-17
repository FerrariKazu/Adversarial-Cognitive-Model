# R4h1 Final Decision

## Decision
BLOCKED_BY_DATA

## Rationale
- The reference population contains 1,019 sequences and is disjoint from the sealed candidate holdout except one dev_select sequence.
- Official masks and camera metadata are recoverable only for 100 banana sequences; the other 9 categories lack official annotation archives.
- Development retrieval is near-saturated and baselines are not genuinely distinct (C/D/F identical).
- A 10-category independent benchmark with viewpoint-separated frames cannot be constructed from current artifacts.

## Exact next action
Materialize or obtain official CO3D annotation metadata and masks for eligible non-banana reference sequences, then rerun R4h1 data and viewpoint audits. Do not proceed to model training.
