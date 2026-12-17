# Multimodal Architecture

**Status:** NORMATIVE for interfaces; DEFERRED for non-RGB execution · **Version:** 1.0

The initial profile executes RGB only. Other modalities have contracts but no
validated implementations.

| Modality | Measurement type | Status |
|---|---|---|
| RGB | detections, masks, object tokens, typed properties | Initial |
| Depth | metric/relative depth + variance | Deferred (Wave 9) |
| Multi-camera | pose-linked geometry, cross-view association | Deferred |
| Audio | event/attribute measurements | Deferred |
| Text | task constraints, reported evidence | Deferred |
| Spatial metadata | camera intrinsics/extrinsics, timestamps | Contract only |

## Common modality envelope

Every modality produces `ModalityMeasurement {modality, sensor_id, timestamp,
coordinate_frame, payload_ref, uncertainty, encoder_version}`. Cross-modal fusion
happens only through evidence factors with explicit proposition scope; there is no
generic concatenation of embeddings into the posterior.

## Calibration requirement

A modality may not contribute a likelihood until its measurement model has a
calibration version and a held-out reliability check. Uncalibrated modalities are
marked `PROVISIONAL` and cannot drive a decision above the abstention threshold.
