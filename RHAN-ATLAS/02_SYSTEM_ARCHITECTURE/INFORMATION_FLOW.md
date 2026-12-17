# Information Flow

**Status:** NORMATIVE · **Version:** 1.0

## Per observation epoch

```
raw bytes
  → validate (SS2)
  → payload_sha256 + decoded content_sha256 (SS2)
  → exact-retransmission test vs acquisition_id (SS2)
  → encoder (SS1): detections, masks, object tokens, scene token, typed heads
  → association proposals (SS3): assignment matrix + births/clutter
  → factor compilation (SS4): φ_g per proposition
  → dependence grouping (SS5): R_g, joint groups, unknown flags
  → reliability/uncertainty attachment (SS6)
  → FL-RBPF batch update (SS7): enumerate, weight, normalize, resample once
  → conflict + uncertainty records (SS7/SS6)
  → prediction (SS8)
  → decision risk / VOI (SS11/SS9/SS10)
  → decision or request (SS11)
  → memory (SS12) + audit (SS13)
```

## Data that must never flow

- Filename-derived frame numbers into identity.
- Attention weights into evidence weights.
- Similarity scores into suppression decisions.
- Encoder confidence into reliability without calibration.
- A predicted state into an observation record.
- A smoothed marginal into a forward boundary checkpoint.
- A repeated factor ID into a second posterior multiplication.

## Version stamping

Every record carries `schema_version`, `producer_version`, and where relevant
`model_artifact_id`, `calibration_version`, `ontology_version`. A downstream
component rejects records with an incompatible major version.
