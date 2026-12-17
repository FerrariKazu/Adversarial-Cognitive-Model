# Association Training

**Status:** NORMATIVE · **Version:** 1.0

## Targets

Positive pairs: same entity across frames (verified by annotation/track).
Negative pairs: different entities, including hard negatives from the same
category and similar appearance.

## Loss

```
L_assoc = BCE(same_entity_score, y)
        + λ_m max(0, m - (s_neg - s_pos))   # margin on gated hard pairs
```

The score is a calibrated log-likelihood ratio, not a probability used directly as
a posterior.

## Protocol

- Split by sequence; no identity leakage.
- Report precision/recall at the gating threshold, and the assignment calibration
  curve.
- Hard negatives include same-category, different-instance pairs (the CO3D
  category label is not an identity label).

## Failure

If association features cannot beat appearance-only cosine on held-out identities,
the feature is `PROVISIONAL` and the assignment falls back to geometry only.
