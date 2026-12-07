"""Image quality / exposure / contrast / visibility estimators (heuristic, UNVALIDATED).

Constants are documented defaults chosen for 8-bit RGB natural images; they are NOT fitted and the resulting
``QualityAssessment.status`` is UNVALIDATED.  Relationship between these scores and classifier error must be measured
(see ``evaluation`` and the quality-vs-error analysis in the gates) before any weight is placed on them.
"""
from __future__ import annotations

import numpy as np

from ..core.provenance import ReliabilityStatus
from ..core.types import ObjectState, QualityAssessment

LAPLACIAN_SHARP_REF = 100.0     # variance of Laplacian at which sharpness score reaches ~0.63 (1-exp(-1))


def _luma(rgb: np.ndarray) -> np.ndarray:
    a = np.asarray(rgb, np.float64)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def _laplacian_var(y: np.ndarray) -> float:
    lap = -4 * y[1:-1, 1:-1] + y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:]
    return float(lap.var())


def assess_image(rgb: np.ndarray, visibility: float = 1.0) -> QualityAssessment:
    """rgb: (H,W,3) uint8. All sub-scores in [0,1]; overall = geometric mean of (sharpness, exposure, contrast)."""
    y = _luma(rgb)
    if y.shape[0] < 3 or y.shape[1] < 3:
        return QualityAssessment(0.0, 0.0, 0.0, 0.0, visibility, "heuristic-v1", ReliabilityStatus.UNVALIDATED)
    sharp = 1.0 - np.exp(-_laplacian_var(y) / LAPLACIAN_SHARP_REF)
    clipped = float(((y < 5) | (y > 250)).mean())
    mean_pen = 1.0 - abs(float(y.mean()) - 127.5) / 127.5
    exposure = float(np.clip((1.0 - clipped) * (0.5 + 0.5 * mean_pen), 0, 1))
    contrast = float(np.clip(y.std() / 64.0, 0, 1))
    q = float((max(sharp, 1e-6) * max(exposure, 1e-6) * max(contrast, 1e-6)) ** (1 / 3))
    return QualityAssessment(float(np.clip(q, 0, 1)), float(sharp), exposure, contrast, float(np.clip(visibility, 0, 1)),
                             "heuristic-v1", ReliabilityStatus.UNVALIDATED)


def assess_object(state: ObjectState, rgb: np.ndarray | None = None) -> QualityAssessment:
    """Quality of one observation of an object: image heuristics (if pixels given) combined with the visibility proxy."""
    if rgb is None:
        return QualityAssessment(float(np.clip(state.quality * max(state.visibility, 0.0), 0, 1)), None, None, None,
                                 float(state.visibility), "visibility-only-v1", ReliabilityStatus.UNVALIDATED)
    qa = assess_image(rgb, state.visibility)
    return QualityAssessment(float(np.clip(qa.quality * max(state.visibility, 0.0) ** 0.5, 0, 1)), qa.sharpness, qa.exposure,
                             qa.contrast, qa.visibility, "heuristic-v1+visibility", ReliabilityStatus.UNVALIDATED)
