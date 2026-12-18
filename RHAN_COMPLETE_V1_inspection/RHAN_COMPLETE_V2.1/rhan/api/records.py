"""``RecordFactory``: the one place where per-view model outputs become provenance-bound ``EvidenceRecord`` objects.

Used by stage S4 (evaluation) and by ``RHANSystem`` (inference), so that both build evidence identically: raw logits are kept as given, a
calibrated vector is attached only through the reliability registry (and stays UNVALIDATED unless a passing certificate that the registry
accepts exists), the mask source is stamped into the metadata, and nothing here ever turns a confidence into a likelihood ratio.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from ..core.provenance import MaskSource, Provenance
from ..core.types import CameraView, ClassSpace, EvidenceRecord, ObjectState, ObservationMeta, QualityAssessment
from ..reliability.calibrators import Calibrator
from ..reliability.certificate import ReliabilityRegistry
from ..reliability.evidence_builder import build_evidence_record


class RecordFactory:
    def __init__(self, classes: ClassSpace, model_id: str, encoder_id: str, calibrator: Optional[Calibrator] = None,
                 registry: Optional[ReliabilityRegistry] = None, mask_source: MaskSource = MaskSource.NONE, source_id: str = "rhan",
                 hash_kind: str = "file_bytes"):
        self.classes, self.model_id, self.encoder_id = classes, model_id, encoder_id
        self.calibrator, self.registry, self.mask_source, self.source_id = calibrator, registry, mask_source, source_id
        self.hash_kind = hash_kind                       # "file_bytes" | "decoded_rgb_uint8" (verifiable) | "synthetic_id" (a label, not a hash)

    def make(self, logits: np.ndarray, sequence_id: str, frame_id: int, image_id: str, *, camera: Optional[CameraView] = None,
             appearance: Optional[np.ndarray] = None, visibility: float = 1.0, quality: float = 1.0,
             box: Optional[Sequence[float]] = None, epistemic: Optional[float] = None, ood_score: Optional[float] = None,
             p_correct: Optional[float] = None, note: str = "") -> EvidenceRecord:
        vis, q = float(np.clip(visibility, 0.0, 1.0)), float(np.clip(quality, 0.0, 1.0))
        extra = {} if box is None else {"box": [float(v) for v in box]}
        meta = ObservationMeta(self.source_id, sequence_id, int(frame_id), image_id, self.hash_kind, camera=camera, extra=extra)
        state = ObjectState(f"obj-{sequence_id}", np.zeros(1, np.float32) if appearance is None else np.asarray(appearance, np.float32),
                            None if box is None else tuple(float(v) for v in box), None, camera, None, vis, q, self.mask_source, None,
                            "ACTIVE" if vis > 0 else "OCCLUDED", int(frame_id), 1, Provenance.INFERRED)
        return build_evidence_record(logits=np.asarray(logits, np.float64), label_space_id=self.classes.space_id, model_id=self.model_id, meta=meta,
                                     encoder_id=self.encoder_id, object_state=state, calibrator=self.calibrator, registry=self.registry,
                                     epistemic=epistemic, ood_score=ood_score, p_correct=p_correct,
                                     quality=QualityAssessment(quality=q, visibility=vis, method="stage-reported"), pipeline_note=note)


def box_tuple(row: np.ndarray) -> Tuple[float, float, float, float]:
    return (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
