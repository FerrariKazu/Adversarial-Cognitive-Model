# MULMON_M1_FINAL_DECISION

## Primary decision

`MULTIVIEW_GAIN_DEMONSTRATED`

## Secondary findings

- Complementary observations produce larger gains than repeated observations.
- Last-view-only processing is substantially worse than accumulated multi-view processing.
- Observation order has no statistically significant population-level effect, but small per-scene variation exists.
- Query-view prediction benefits from recurrent slot-state updates.
- The architecture is suitable as a fixed recurrent baseline for RHAN component ablations.
- Passive evidence provenance can be added at the harness level without changing model outputs, subject to RNG control for exact replay.

## Justification

On 200 CLEVR-MV test scenes, sequential accumulation of 5 distinct views improved query-view reconstruction RMSE from 0.0653 to 0.0465 and query-view segmentation mIoU from 0.6510 to 0.7299, relative to a single view. The improvement over last-view-only processing was 0.0277 RMSE and 0.1273 mIoU, with 95% bootstrap confidence intervals excluding zero. Repeated-view processing was intermediate, showing that complementary evidence contributes beyond update count.

## Authorization implication

This result authorizes controlled RHAN evidence-memory ablations on the same benchmark. It does not authorize new neural training or canonical architecture changes.
