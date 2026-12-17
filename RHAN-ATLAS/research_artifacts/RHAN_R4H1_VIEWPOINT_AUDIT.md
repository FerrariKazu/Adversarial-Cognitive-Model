# R4h1 Viewpoint Audit

## Scope
Banana reference sequences only: 100 sequences, 17854 annotated frames.

## Consecutive-frame motion
- Rotation: min 0.00°, median 1.85°, max 173.68°.
- 99.53% of consecutive pairs are below 10°.
- Timestamps: min 0.043s, median 0.074s, max 13.593s.
- Frame indices: min 1, median 1.0, max 109.

## Sequence-level diversity
- Sequences with at least one pair >= 30°: 100/100.
- Sequences where the best query frame has min rotation >= 15° to all other frames: 44/100.
- Sequences where median evidence-query rotation >= 30°: 33/100.

## Mask size
- Median mask fraction: 0.0406.
- Minimum mask fraction: 0.0000.

## Conclusion
CO3D banana sequences contain substantial viewpoint diversity overall, but consecutive frames are often near-duplicates. A naive first-N/last-frame split is unsuitable; query and evidence frames must be selected by measured rotation separation. Camera metadata is unavailable for the other nine categories.
