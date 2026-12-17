# Wave 9 — Multimodal Expansion

**Status:** DEFERRED · **Version:** 1.0

## Deliverables

- Depth adapter and measurement model.
- Multi-camera pose-linked geometry (structured Gaussian).
- Audio/text measurement adapters.
- Cross-modal factor compiler with calibration.

## Prerequisites

Waves 3–5; modality calibration protocol.

## Tests

Per-modality calibration; cross-modal factor ablation; no unsupported metric claim;
multi-camera association on synthetic geometry.

## Acceptance

Modality gate: each modality passes its own calibration and adds measurable
information on held-out data; otherwise it stays `PROVISIONAL`.

## Rollback

Disable the modality; the RGB profile remains valid.
