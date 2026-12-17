# R4h0 Data Feasibility

## Status
Development data only. No independent validation claim is made.

## Official CO3D index
Total sequences: 6,906 across 10 categories.

| Category | Official | Excluded | Eligible |
|---|---:|---:|---:|
| apple | 919 | 134 | 785 |
| banana | 675 | 138 | 537 |
| bottle | 850 | 140 | 710 |
| bowl | 705 | 110 | 595 |
| cake | 482 | 138 | 344 |
| cup | 603 | 140 | 463 |
| donut | 276 | 118 | 158 |
| orange | 921 | 140 | 781 |
| sandwich | 394 | 130 | 264 |
| vase | 1081 | 140 | 941 |
| Total | 6906 | 1328 | 5578 |

## Acquisitions
- Candidate G5 holdout: 316 sequences, 2,040 frames, materialized; sealed and not inspected beyond manifest.
- Reference acquisition: 1,019 sequences, 174,098 frames, materialized as images only; no masks or frame selection currently available.

## R4g partitions
- train: 100 sequences / 800 frames (96 with 8 cached frames used for development baselines)
- dev_select: 50 / 400
- dev_ms: 46 / 368
- independent: 45 / 360
- total: 241 sequences

## Camera pose validation (banana development sequences)
- 9 banana sequences validated.
- Maximum orthogonality error: 8.15e-08.
- Minimum determinant: 0.999999915.
- Selected-frame rotation gaps: min 2.87°, median 56.44°, max 96.00°; 3.28% of adjacent pairs below 10°.

## Conclusion
Development data is sufficient for deterministic prototype and development-only baselines. Fresh independent evaluation data with masks is not currently available, so no independent validation claim is made.
