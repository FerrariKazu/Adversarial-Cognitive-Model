# CO3D Data Facts

**Status:** HISTORICAL · **Version:** 1.0

## What the data provides (as used in the validity study)

- 1145 frames across 150 sequences; train 720 / val 240 / test 185 (excluded).
- 3 categories: apple, banana, bottle.
- Object-centric sequences with category labels and frames.
- Camera pose for 378/1145 frames, **banana only**.
- `camera_name` null everywhere.

## What it does not provide

- Camera identity/session grouping.
- Dense multi-object tracks.
- Per-frame reliability labels.
- Dependence ground truth.
- Confirmatory data not already exposed.

## Data defects found

- 18.4% filename/annotation frame-number mismatch.
- Zero exact duplicates in the permitted split; natural duplicates exist only in
  the excluded test partition (7 occurrences).
- Similarity and viewpoint separation co-occur; similarity is not dependence.

## Blueprint consequence

- No camera/session dependence claim.
- Provenance only from annotations; filenames untrusted.
- Near-duplicate identity is probabilistic and not validated.
- Any new dataset must supply its own manifest and provenance.
