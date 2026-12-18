"""Assemble a provenance-bound EvidenceRecord from one observation's model outputs.

Keeps raw logits, normalised scores, calibrated probabilities (only with a registry-backed certificate), uncertainty
descriptors, quality/visibility and the pipeline provenance in separate fields.  Never turns a confidence into a
likelihood ratio (that decision belongs to W3's integrator and is explicit there).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from ..core.provenance import MaskSource, Provenance, ReliabilityStatus
from ..core.types import (EvidenceRecord, FeatureRef, ObjectState, ObservationMeta, QualityAssessment, ScoreSet, Uncertainty)
from .calibrators import Calibrator
from .certificate import ReliabilityRegistry
from .error_predictor import ErrorPredictor


def build_evidence_record(*, logits: np.ndarray, label_space_id: str, model_id: str, meta: ObservationMeta, encoder_id: str,
                          feature_ref: Optional[FeatureRef] = None, object_state: Optional[ObjectState] = None,
                          calibrator: Optional[Calibrator] = None, registry: Optional[ReliabilityRegistry] = None,
                          epistemic: Optional[float] = None, aleatoric: Optional[float] = None, ood_score: Optional[float] = None,
                          p_correct: Optional[float] = None, error_predictor: Optional[ErrorPredictor] = None,
                          quality: Optional[QualityAssessment] = None, pipeline_note: str = "") -> EvidenceRecord:
    logits = np.asarray(logits, np.float64).reshape(-1)
    if calibrator is not None:
        if registry is None:
            # no registry => the calibrated vector is attached as UNVALIDATED: it can be inspected but never claimed
            from ..core.types import CalibrationInfo
            scores = ScoreSet(logits, label_space_id, model_id, calibrator.apply(logits[None])[0],
                              CalibrationInfo(calibrator.method, calibrator.params_hash(), ReliabilityStatus.UNVALIDATED, None))
        else:
            scores = registry.attach_calibration(logits, calibrator, model_id, label_space_id)
    else:
        scores = ScoreSet(logits, label_space_id, model_id)
    basis = scores.calibrated_probs() if scores.is_calibrated else scores.normalized()
    u = Uncertainty.from_probs(basis, method="descriptors-of-calibrated" if scores.is_calibrated else "descriptors-of-normalized")
    status, cid = ReliabilityStatus.NONE, None
    if p_correct is not None:
        status = ReliabilityStatus.UNVALIDATED
        if registry is not None and error_predictor is not None:
            status, cid = registry.status_for("error_predictor", model_id, label_space_id, error_predictor.params_hash())
    u = Uncertainty(u.entropy, u.margin, u.max_prob, epistemic, aleatoric, ood_score, p_correct, u.method, status, cid)
    ms = object_state.mask_source if object_state is not None else MaskSource.NONE
    extra: Dict[str, Any] = dict(meta.extra)
    extra["mask_source"] = ms.value
    if object_state is not None:
        extra["object_status"] = object_state.status
    meta2 = ObservationMeta(meta.source_id, meta.sequence_id, meta.frame_id, meta.image_sha256, meta.hash_kind, meta.timestamp,
                            meta.camera, meta.image_size, extra)
    note = ";".join(x for x in (pipeline_note, f"mask_source={ms.value}", f"calibration={scores.calibration.status.value if scores.calibration else 'none'}") if x)
    return EvidenceRecord(meta2, scores, u, quality or QualityAssessment(), feature_ref,
                          object_state.object_id if object_state is not None else None, Provenance.OBSERVED, note, encoder_id)
