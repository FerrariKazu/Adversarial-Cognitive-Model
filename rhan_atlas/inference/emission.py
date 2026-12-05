"""Production 64-query emission path (F-10 status A.1).

The provenance contract in :mod:`rhan_atlas.inference.provenance` can prove that
a candidate population is internally consistent with a content-addressed raw
artifact, but by itself it only ever sees arrays someone handed it.  This module
is the missing link: it runs the project's real perception encoder on a frame,
takes the head's raw output for all 64 object queries, converts it to the
canonical raw format, writes the artifact, and derives the candidates from it.

What an emission record establishes
-----------------------------------
* The 64 rows were produced by a forward pass of the declared encoder class
  (``VisualEncoder``: real FPN, real ``QueryDecoder`` with its 64 object
  queries, real ``TypedHeads``) rather than by a fixture.
* The checkpoint file used for that pass is content-addressed; its bytes are
  hashed and compared to the declared SHA-256 *before* loading, and loading is
  strict.
* No threshold, no NMS and no reordering is applied: row ``i`` is query slot
  ``i``, and every slot is retained.

What it does **not** establish (status B remains unclaimed)
----------------------------------------------------------
Running a frozen encoder is not evidence that the head was *trained*.  Training
status is a declaration supplied by the caller (``head_state``) together with a
hash of the training record; neither can be proven by this module.  The default
and the value used by this repository's current tests is ``untrained``: a
randomly initialised head inside the real architecture, or a substituted
backbone.  Status B in the G5 audit additionally requires the frozen, trained
detection head that D-10 authorises, which does not exist yet.

The status reported is therefore ``A1_genuine_emission_unverified_training``:
genuine model emission through the production code, no trained-head claim.
"""

from __future__ import annotations

import platform
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rhan_atlas.evaluation.detection import DetectionCandidate
from rhan_atlas.evaluation.g5_contract import FrameManifest
from rhan_atlas.inference.provenance import (
    QUERY_SLOTS,
    InferenceSpec,
    ProvenanceError,
    QueryProvenanceManifest,
    RawFrameOutput,
    build_query_provenance,
    candidates_from_raw,
    verify_query_provenance,
)
from rhan_atlas.serialization.canonical import atomic_write_json, sha256_bytes

IMPLEMENTATION_ID = "rhan-query-emitter/v1"
EMISSION_STATUS = "A1_genuine_emission_unverified_training"
EMISSION_SCHEMA = "rhan-query-emission-attestation/v1"

#: Source files that define the emission path.  Hashing this ordered set binds an
#: emission record to the implementation that produced it.
IMPLEMENTATION_SOURCES = (
    "rhan_atlas/inference/emission.py",
    "rhan_atlas/inference/provenance.py",
    "rhan_atlas/perception/encoder.py",
    "rhan_atlas/perception/heads.py",
    "rhan_atlas/evaluation/detection.py",
    "rhan_atlas/evaluation/g5_contract.py",
)

HEAD_STATES = ("untrained", "trained")


class EmissionError(RuntimeError):
    """Raised when the production emission path cannot honour the contract."""


def _package_root() -> Path:
    return Path(__file__).resolve().parents[2]


def emission_implementation_sha256() -> str:
    """SHA-256 over the ordered ``IMPLEMENTATION_SOURCES`` file hashes."""

    root = _package_root()
    lines: list[str] = []
    for relative in IMPLEMENTATION_SOURCES:
        path = root / relative
        if not path.is_file():
            raise EmissionError(f"implementation source is missing: {relative}")
        lines.append(f"{relative} {sha256_bytes(path.read_bytes())}")
    return sha256_bytes("\n".join(lines).encode("utf-8"))


def frozen_checkpoint_sha256(path: str | Path) -> str:
    """Content hash of a frozen checkpoint file's exact bytes."""

    checkpoint = Path(path)
    if not checkpoint.is_file():
        raise EmissionError(f"frozen checkpoint not found: {checkpoint}")
    return sha256_bytes(checkpoint.read_bytes())


def box_center_to_xyxy(box_mean: Sequence[float]) -> tuple[float, float, float, float]:
    """Convert a normalized ``(cx, cy, w, h)`` head box to clipped ``x1,y1,x2,y2``.

    The head emits bounded center/size parameters (``sigmoid`` in
    ``TypedHeads``).  Detection AP uses corner coordinates, so the conversion is
    fixed here: corners are computed in float64 from the float32 head values and
    clipped to the image plane.  This is a coordinate change, not a filter.
    """

    if len(box_mean) != 4:
        raise EmissionError(f"box_mean must have four values, got {len(box_mean)}")
    values = [float(value) for value in box_mean]
    if not all(np.isfinite(values)):
        raise EmissionError("box_mean contains non-finite values")
    cx, cy, width, height = values
    if width <= 0.0 or height <= 0.0:
        raise EmissionError("box width and height must be positive")
    x1 = min(max(cx - width / 2.0, 0.0), 1.0)
    y1 = min(max(cy - height / 2.0, 0.0), 1.0)
    x2 = min(max(cx + width / 2.0, 0.0), 1.0)
    y2 = min(max(cy + height / 2.0, 0.0), 1.0)
    if x2 < x1 or y2 < y1:
        raise EmissionError("clipped box corners are not ordered")
    return (x1, y1, x2, y2)


def raw_from_measurements(measurements: Any, *, batch_index: int = 0) -> RawFrameOutput:
    """Collect the 64 raw query rows from one frame of encoder measurements.

    ``measurements`` is the ``VisualMeasurements`` object returned by
    ``VisualEncoder.encode``.  The function refuses anything other than exactly
    one query row per slot 0..63 for the selected batch element.
    """

    detections = [d for d in measurements.detections if d.batch_index == batch_index]
    if len(detections) != QUERY_SLOTS:
        raise EmissionError(
            f"encoder returned {len(detections)} rows for batch {batch_index}; "
            f"the contract requires exactly {QUERY_SLOTS}"
        )
    slots = sorted(detection.query_index for detection in detections)
    if slots != list(range(QUERY_SLOTS)):
        raise EmissionError(
            f"encoder query indices are not exactly 0..63: got {slots[:5]}…"
        )
    by_slot = {detection.query_index: detection for detection in detections}
    objectness = np.empty(QUERY_SLOTS, dtype="<f4")
    boxes = np.empty((QUERY_SLOTS, 4), dtype="<f4")
    category_width = int(by_slot[0].category_logits.numel())
    categories = np.empty((QUERY_SLOTS, category_width), dtype="<f4")
    for slot in range(QUERY_SLOTS):
        detection = by_slot[slot]
        objectness[slot] = float(detection.objectness_logit.item())
        boxes[slot] = box_center_to_xyxy(detection.box_mean.tolist())
        logits = detection.category_logits.detach().cpu().numpy().astype("<f4")
        if logits.shape != (category_width,):
            raise EmissionError(
                f"query {slot} category logits have shape {logits.shape}, "
                f"expected ({category_width},)"
            )
        categories[slot] = logits
    return RawFrameOutput(
        objectness_logits=objectness,
        boxes=boxes,
        category_logits=categories,
        query_slots=np.arange(QUERY_SLOTS, dtype="<i2"),
    )


def emit_frame_raw(encoder: Any, image: Any, *, batch_index: int = 0) -> RawFrameOutput:
    """Run one frame through the production encoder and return its raw output."""

    measurements = encoder.encode(image)
    if int(getattr(measurements, "batch_size", 1)) != 1:
        raise EmissionError(
            f"one frame must encode as batch 1, got {measurements.batch_size}"
        )
    return raw_from_measurements(measurements, batch_index=batch_index)


def load_frozen_encoder(
    encoder: Any,
    checkpoint_path: str | Path,
    *,
    expected_checkpoint_sha256: str,
) -> str:
    """Verify the checkpoint bytes, then strictly load them into ``encoder``.

    Returns the verified file hash.  Loading is ``strict=True`` so a checkpoint
    that does not describe this architecture fails instead of silently leaving
    randomly initialised parameters in place.  The module is then put in
    ``eval`` mode with gradients disabled, because a provenance run must not
    update weights.
    """

    import torch

    actual = frozen_checkpoint_sha256(checkpoint_path)
    if actual != expected_checkpoint_sha256:
        raise EmissionError(
            f"frozen checkpoint hash mismatch: {actual} != {expected_checkpoint_sha256}"
        )
    state = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    if isinstance(state, Mapping) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, Mapping):
        raise EmissionError("frozen checkpoint does not contain a state dict")
    incompatible = encoder.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise EmissionError(
            "checkpoint did not load strictly: "
            f"missing={list(incompatible.missing_keys)}, "
            f"unexpected={list(incompatible.unexpected_keys)}"
        )
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return actual


@dataclass(frozen=True)
class EmissionAttestation:
    """What was run, under which frozen bytes, and what it does not prove."""

    implementation_id: str
    implementation_sha256: str
    inference_sha256: str
    checkpoint_sha256: str
    checkpoint_file_verified: bool
    head_state: str
    trained_head_evidence_sha256: str | None
    frame_manifest_sha256: str
    provenance_manifest_sha256: str
    frame_count: int
    candidate_count: int
    torch_version: str
    python_version: str
    raw_output_sha256: Mapping[str, str]

    def __post_init__(self) -> None:
        if self.head_state not in HEAD_STATES:
            raise EmissionError(f"head_state must be one of {HEAD_STATES}")
        if not self.checkpoint_file_verified:
            raise EmissionError("an emission record requires a verified checkpoint file")
        if self.frame_count < 1:
            raise EmissionError("an emission record requires at least one frame")
        if self.candidate_count != self.frame_count * QUERY_SLOTS:
            raise EmissionError(
                f"candidate count {self.candidate_count} != frames x 64 "
                f"({self.frame_count * QUERY_SLOTS})"
            )

    @property
    def status(self) -> str:
        return EMISSION_STATUS

    @property
    def genuine_model_emission(self) -> bool:
        return True

    @property
    def qualifies_as_status_b(self) -> bool:
        """Status B additionally needs frozen *trained* head evidence."""

        return (
            self.head_state == "trained"
            and isinstance(self.trained_head_evidence_sha256, str)
            and len(self.trained_head_evidence_sha256) == 64
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": EMISSION_SCHEMA,
            "status": self.status,
            "genuine_model_emission": self.genuine_model_emission,
            "qualifies_as_status_b": self.qualifies_as_status_b,
            "implementation_id": self.implementation_id,
            "implementation_sha256": self.implementation_sha256,
            "inference_sha256": self.inference_sha256,
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_file_verified": self.checkpoint_file_verified,
            "head_state": self.head_state,
            "trained_head_evidence_sha256": self.trained_head_evidence_sha256,
            "frame_manifest_sha256": self.frame_manifest_sha256,
            "provenance_manifest_sha256": self.provenance_manifest_sha256,
            "frame_count": self.frame_count,
            "candidate_count": self.candidate_count,
            "torch_version": self.torch_version,
            "python_version": self.python_version,
            "raw_output_sha256": dict(sorted(self.raw_output_sha256.items())),
            "limitations": (
                "Content-addressed provenance and a reproducible derivable "
                "population. Not cryptographic execution attestation: the "
                "training status of the head is declared, not proven, and a "
                "substituted backbone is not the DINOv2 ViT-B/14 checkpoint."
            ),
        }

    def write(self, path: str | Path) -> str:
        atomic_write_json(path, self.to_dict())
        return sha256_bytes(Path(path).read_bytes())


def emit_population(
    encoder: Any,
    frame_manifest: FrameManifest,
    images: Mapping[tuple[str, str], Any],
    spec: InferenceSpec,
    artifact_dir: str | Path,
    *,
    head_state: str = "untrained",
    trained_head_evidence_sha256: str | None = None,
) -> tuple[tuple[DetectionCandidate, ...], QueryProvenanceManifest, EmissionAttestation]:
    """Emit, address and verify the 64-query population for a frame manifest.

    Every frame is encoded exactly once, in canonical ``(sequence_id, frame_id)``
    order.  The resulting candidates are re-derived from the written artifacts by
    the independent verifier before being returned, so a bug in the emitter
    cannot produce a population that silently disagrees with its own artifact.
    """

    import torch

    expected = set(frame_manifest.frame_keys)
    supplied = set(images)
    if supplied != expected:
        raise EmissionError(
            "supplied frames must exactly match the frame manifest: "
            f"missing={sorted(expected - supplied)}, "
            f"extra={sorted(supplied - expected)}"
        )

    raw_outputs: dict[tuple[str, str], RawFrameOutput] = {}
    for key in sorted(expected):
        raw = emit_frame_raw(encoder, images[key])
        if raw.category_count != len(spec.category_names):
            raise EmissionError(
                f"frame {key[0]}/{key[1]} head emitted {raw.category_count} "
                f"categories, spec declares {len(spec.category_names)}"
            )
        raw_outputs[key] = raw

    provenance = build_query_provenance(
        frame_manifest, spec, raw_outputs, artifact_dir
    )

    candidates: list[DetectionCandidate] = []
    for key in sorted(expected):
        candidates.extend(
            candidates_from_raw(key[0], key[1], raw_outputs[key], spec)
        )

    report = verify_query_provenance(
        candidates, frame_manifest, provenance, spec, artifact_dir
    )

    attestation = EmissionAttestation(
        implementation_id=spec.implementation_id,
        implementation_sha256=spec.implementation_sha256,
        inference_sha256=spec.identity_sha256(),
        checkpoint_sha256=spec.checkpoint_sha256,
        checkpoint_file_verified=True,
        head_state=head_state,
        trained_head_evidence_sha256=trained_head_evidence_sha256,
        frame_manifest_sha256=report.frame_manifest_sha256,
        provenance_manifest_sha256=report.provenance_manifest_sha256,
        frame_count=report.frame_count,
        candidate_count=report.candidate_count,
        torch_version=getattr(torch, "__version__", "unavailable"),
        python_version=platform.python_version(),
        raw_output_sha256=report.raw_output_sha256,
    )
    return tuple(candidates), provenance, attestation


def build_inference_spec(
    *,
    checkpoint_sha256: str,
    category_names: Sequence[str],
    config: Mapping[str, Any] | None = None,
) -> InferenceSpec:
    """Build an :class:`InferenceSpec` for this emitter implementation."""

    return InferenceSpec(
        implementation_id=IMPLEMENTATION_ID,
        implementation_sha256=emission_implementation_sha256(),
        checkpoint_sha256=checkpoint_sha256,
        config=dict(config or {}),
        category_names=tuple(category_names),
    )


__all__ = [
    "EMISSION_SCHEMA",
    "EMISSION_STATUS",
    "EmissionAttestation",
    "EmissionError",
    "HEAD_STATES",
    "IMPLEMENTATION_ID",
    "IMPLEMENTATION_SOURCES",
    "box_center_to_xyxy",
    "build_inference_spec",
    "emit_frame_raw",
    "emit_population",
    "emission_implementation_sha256",
    "frozen_checkpoint_sha256",
    "load_frozen_encoder",
    "raw_from_measurements",
]
