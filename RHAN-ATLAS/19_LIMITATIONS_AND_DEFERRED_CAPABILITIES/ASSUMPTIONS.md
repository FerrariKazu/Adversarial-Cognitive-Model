# Assumptions

**Status:** NORMATIVE · **Version:** 1.0

| ID | Assumption | Where used | If violated |
|---|---|---|---|
| A-01 | One fixed RGB camera | initial profile | Metric/pose claims invalid |
| A-02 | Image-plane geometry is sufficient for the task | state model | 3D tasks unsupported |
| A-03 | Per-entity Gaussian factorization | UKF | Cross-entity covariance lost |
| A-04 | Markov transition given previous state | world model | Long-memory dynamics biased |
| A-05 | Conditional independence given state/association/R | factor model | Overcount if R wrong |
| A-06 | Detection/clutter intensities calibrated | assignment | Biased births/clutter |
| A-07 | Association is conditionally independent across epochs | filter | Temporal assignment errors |
| A-08 | Maximum entity count is bounded | particles | Overflow → incomplete |
| A-09 | Annotation-derived provenance is valid | grouping | Wrong groups |
| A-10 | Filenames are untrusted | identity | Wrong frame ids |
| A-11 | Calibration fit on validation generalizes to deployment | decisions | Miscalibrated probabilities |
| A-12 | Similarity is not dependence | grouping | Invalid suppression |
| A-13 | Exact decoded-pixel equality is the duplicate test | canonicalization | Alpha/EXIF caveats |
| A-14 | No unmeasured confounder for causal claims | SCM | Effect not identified |
| A-15 | The encoder's input matches the canonical hash domain | duplicates | Invariance could fail |
