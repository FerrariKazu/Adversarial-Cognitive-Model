"""World-model state objects with programmatic provenance separation.

* ``Step``/``ObjectTrajectory`` hold what was OBSERVED (or SIMULATED in the testbed); ``append`` enforces monotone time and the
  trajectory's declared provenance.
* ``PredictedObservation`` is a different type with ``provenance=PREDICTED``; it has no path into an evidence ledger
  (``as_evidence_record`` raises) — planners may build a *what-if* record via ``rollout.hypothetical_record`` that the ledger and the
  production integrator both refuse.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..core.errors import ProvenanceError
from ..core.provenance import Provenance
from ..core.types import CameraView


@dataclass(frozen=True)
class Step:
    frame_id: int
    feature: np.ndarray               # (D,) object appearance (frozen-feature space)
    pose: np.ndarray                  # (7,) camera_pose_features
    visibility: float = 1.0
    quality: float = 1.0
    provenance: Provenance = Provenance.OBSERVED
    camera: Optional[CameraView] = None


class ObjectTrajectory:
    """Time-ordered observations of one object. All steps share one provenance (OBSERVED, or SIMULATED in a testbed)."""

    def __init__(self, object_id: str, provenance: Provenance = Provenance.OBSERVED):
        if provenance not in (Provenance.OBSERVED, Provenance.SIMULATED):
            raise ProvenanceError("a trajectory can only hold OBSERVED or SIMULATED steps; predictions are a separate type")
        self.object_id, self.provenance = object_id, provenance
        self.steps: List[Step] = []

    def append(self, step: Step) -> None:
        if step.provenance != self.provenance:
            raise ProvenanceError(f"trajectory {self.object_id!r} is {self.provenance.value}; refused a {step.provenance.value} step")
        if self.steps and step.frame_id <= self.steps[-1].frame_id:
            raise ValueError("steps must have strictly increasing frame ids (no reordering / duplicates)")
        self.steps.append(step)

    def __len__(self) -> int:
        return len(self.steps)

    def arrays(self) -> Tuple[np.ndarray, ...]:
        return (np.stack([s.feature for s in self.steps]), np.stack([s.pose for s in self.steps]),
                np.array([s.visibility for s in self.steps], np.float32), np.array([s.frame_id for s in self.steps], np.int64))


@dataclass(frozen=True)
class PredictedObservation:
    """A forecast of a not-yet-made observation. NEVER evidence."""

    object_id: str
    query_frame: int
    mean: np.ndarray
    std: np.ndarray                  # total predictive std (aleatoric + epistemic when an ensemble is used)
    visibility_prob: float
    epistemic_std: Optional[np.ndarray] = None
    model_id: str = ""
    provenance: Provenance = Provenance.PREDICTED
    reliability: str = "UNVALIDATED"

    def as_evidence_record(self, *_a, **_k):
        raise ProvenanceError("a PREDICTED observation can never be converted into observed evidence")


def trajectory_from_arrays(object_id: str, features: np.ndarray, poses: np.ndarray, frame_ids: Sequence[int],
                           visibility: Optional[np.ndarray] = None, provenance: Provenance = Provenance.OBSERVED) -> ObjectTrajectory:
    t = ObjectTrajectory(object_id, provenance)
    for i in range(len(features)):
        t.append(Step(int(frame_ids[i]), np.asarray(features[i], np.float32), np.asarray(poses[i], np.float32),
                      1.0 if visibility is None else float(visibility[i]), 1.0, provenance))
    return t
