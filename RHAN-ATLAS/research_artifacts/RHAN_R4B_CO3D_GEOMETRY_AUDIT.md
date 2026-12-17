# RHAN_R4B_CO3D_GEOMETRY_AUDIT

**Date:** 2026-12-01
**Status:** ACTUAL (filesystem + annotation inspection)
**Track:** Isolated R4b development research. R3c preserved.

## 1. What was inspected

- `data/co3d/` (zips, extracted annotations).
- `data/co3d/banana_extracted/banana/frame_annotations.jgz` (123,262 frame records).
- `data/g5_development/images/` (339 sequences, 10 categories).
- R4 reconciliation: 20 sequences remain truly unused after R3+R4 consumption.

## 2. Camera geometry availability

CO3D frame annotations contain, per frame:
- `viewpoint.R`: 3x3 rotation matrix.
- `viewpoint.T`: 3-vector translation.
- `viewpoint.focal_length`: 2-vector (ndc_isotropic).
- `viewpoint.principal_point`: 2-vector.
- `viewpoint.intrinsics_format`: "ndc_isotropic".
- `image.size`: (W,H).

So intrinsics and extrinsics ARE available in the CO3D source annotations.

## 3. Availability in this repository

- Only `banana` has extracted CO3D annotations locally (`data/co3d/banana_extracted/banana/frame_annotations.jgz`). Zips present: `banana_000.zip`, `banana_001.zip`. No other category has extracted annotations or zips in this repo.
- Of the 20 R4b remaining sequences, only 3 are banana (`41_1922_5519`, `41_1936_5590`, `434_61625_120799`); the other 17 (apple, bowl, bottle, cup, vase, orange, cake, donut) have no local CO3D annotations.
- Therefore camera geometry is verifiable for banana sequences only in this environment.

## 4. Sequence-name matching

- g5_development sequence IDs (e.g. `41_1925_5792`) match CO3D `sequence_name` for banana. Verified: `41_1925_5792` is present in frame_annotations.
- Frame-level matching: g5 sequences contain frames `frame000001..frame000008`; CO3D annotations contain many more frames per sequence. Geometry is available for the specific frames used if the sequence is banana.

## 5. Conclusion

- **R4b is single-image, multi-glimpse.** No multi-view reconstruction is claimed.
- A view-aligned memory experiment is **feasible only for banana sequences** (3 of 20 R4b sequences) given local data. For the other 9 categories, CO3D geometry would need to be extracted from source zips (not present locally) before any cross-view canvas claim.
- Do not carry a 2D image-space canvas across different camera viewpoints. Multi-view memory is deferred until geometry is available for all categories and verified at frame level.
- No CO3D geometry was used in the R4b reconstruction experiment. All R4b results are single-view.

## 6. Label

ACTUAL (filesystem + annotation inspection). No geometry used in experiment.