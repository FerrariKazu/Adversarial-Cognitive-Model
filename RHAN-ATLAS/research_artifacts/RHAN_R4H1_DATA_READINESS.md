# R4h1 Data Readiness

## Reference acquisition
- 1,019 sequences across 10 categories.
- 946 sequences have at least 8 materialized frames.
- Category counts: apple 109, banana 100, bottle 110, bowl 100, cake 100, cup 100, donut 100, orange 100, sandwich 100, vase 100.

## Population disjointness
- No overlap with the sealed G5 candidate holdout.
- One overlap with R4g dev_select: `69_5482_12843` (must be excluded for independent use).

## Masks and camera metadata
- No masks are materialized in the reference acquisition.
- Official CO3D annotation metadata is available only for banana: 100 sequences, 94 with at least 8 annotated frames.
- No official annotation metadata is available for the other 9 categories in the current archives.

## Conclusion
The reference population is large enough in principle, but a 10-category independent benchmark with masks and viewpoint metadata is blocked by missing artifacts for non-banana categories.
