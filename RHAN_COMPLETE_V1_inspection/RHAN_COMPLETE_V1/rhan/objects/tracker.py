"""Persistent object identity: Hungarian association over appearance + geometry, with occlusion handling.

* cost = w_app * (1 - cos(appearance)) + w_box * (1 - IoU(predicted box, detection box)); the box term is
  down-weighted for tracks that have been unseen for ``age`` frames (their position is uncertain, appearance
  is the only reliable cue after an occlusion).
* A track that is unmatched stays OCCLUDED for ``max_age`` frames, then LOST; a LOST identity is never
  silently reused (a re-appearance after LOST becomes a NEW identity — documented limitation).
* Camera motion: if camera poses are available, ``pose_compensation`` shrinks the box weight in proportion to the
  viewpoint change between frames (a large camera move invalidates the constant-position assumption).
* Output ``ObjectState`` has provenance INFERRED: identity is an inference, not an observation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..core.config import BaseConfig
from ..core.provenance import MaskSource, Provenance
from ..core.types import CameraView, ObjectState, viewpoint_angle
from .pooling import iou_boxes


@dataclass(frozen=True)
class TrackerConfig(BaseConfig):
    w_app: float = 1.0
    w_box: float = 0.7
    gate_cost: float = 0.9          # max accepted association cost (documented default, tune on DEV)
    max_age: int = 6
    app_momentum: float = 0.7       # EMA weight of the existing track appearance
    pose_compensation: bool = True
    pose_scale_rad: float = 0.6     # viewpoint change at which box weight is halved


@dataclass
class Detection:
    appearance: np.ndarray
    box_xyxy: Tuple[float, float, float, float]
    visibility: float = 1.0
    quality: float = 1.0
    camera: Optional[CameraView] = None
    mask_source: MaskSource = MaskSource.PREDICTED


@dataclass
class Track:
    track_id: str
    appearance: np.ndarray
    box: np.ndarray
    last_frame: int
    last_camera: Optional[CameraView]
    hits: int = 1
    unseen: int = 0
    status: str = "ACTIVE"
    max_area: float = 1e-6
    prev_appearance: Optional[np.ndarray] = None
    mask_source: MaskSource = MaskSource.PREDICTED


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


class Tracker:
    def __init__(self, cfg: Optional[TrackerConfig] = None, prefix: str = "obj"):
        self.cfg = cfg or TrackerConfig()
        self.prefix = prefix
        self.tracks: Dict[str, Track] = {}
        self._next = 0
        self.last_frame = -10 ** 9
        self.last_assignment: List[str] = []

    def _new_id(self) -> str:
        i = f"{self.prefix}-{self._next:05d}"
        self._next += 1
        return i

    def cost_matrix(self, dets: Sequence[Detection], tracks: Sequence[Track], camera: Optional[CameraView]) -> np.ndarray:
        C = np.zeros((len(tracks), len(dets)))
        for i, t in enumerate(tracks):
            wbox = self.cfg.w_box / (1.0 + t.unseen)
            if self.cfg.pose_compensation and camera is not None and t.last_camera is not None:
                wbox *= 1.0 / (1.0 + viewpoint_angle(camera, t.last_camera) / self.cfg.pose_scale_rad)
            for j, d in enumerate(dets):
                C[i, j] = self.cfg.w_app * (1 - _cos(t.appearance, d.appearance)) + wbox * (1 - iou_boxes(t.box, np.asarray(d.box_xyxy)))
        return C

    def update(self, frame_id: int, dets: Sequence[Detection], camera: Optional[CameraView] = None) -> List[ObjectState]:
        """Associate this frame's detections. ``self.last_assignment[j]`` is the track id given to detection j.
        Returns ACTIVE states for detections followed by OCCLUDED states for tracks currently unseen."""
        if frame_id <= self.last_frame:
            raise ValueError("frames must be processed in strictly increasing order (no future/duplicate frames)")
        self.last_frame = frame_id
        live = [t for t in self.tracks.values() if t.status != "LOST"]
        assign: List[Optional[str]] = [None] * len(dets)
        seen: set = set()
        if live and dets:
            C = self.cost_matrix(dets, live, camera)
            r, c = linear_sum_assignment(C)
            for i, j in zip(r, c):
                if C[i, j] <= self.cfg.gate_cost:
                    self._assign(live[i], dets[j], frame_id, camera)
                    assign[j] = live[i].track_id
                    seen.add(live[i].track_id)
        for j, d in enumerate(dets):
            if assign[j] is not None:
                continue
            tid = self._new_id()
            box = np.asarray(d.box_xyxy, np.float64)
            self.tracks[tid] = Track(tid, np.asarray(d.appearance, np.float64), box, frame_id, camera or d.camera, 1, 0,
                                     "ACTIVE", self._area(box), None, d.mask_source)
            assign[j] = tid
            seen.add(tid)
        for t in live:
            if t.track_id not in seen:
                t.unseen += 1
                t.status = "OCCLUDED" if t.unseen <= self.cfg.max_age else "LOST"
        self.last_assignment = [str(a) for a in assign]
        active = [self._state(self.tracks[tid], d) for tid, d in zip(self.last_assignment, dets)]
        occ = [self._state_unseen(t) for t in self.tracks.values() if t.status == "OCCLUDED"]
        return active + sorted(occ, key=lambda s: s.object_id)

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _area(b: np.ndarray) -> float:
        return float(max((b[2] - b[0]) * (b[3] - b[1]), 1e-6))

    def _assign(self, t: Track, d: Detection, frame_id: int, camera: Optional[CameraView]) -> None:
        a = np.asarray(d.appearance, np.float64)
        t.prev_appearance = t.appearance.copy()
        m = self.cfg.app_momentum
        t.appearance = m * t.appearance + (1 - m) * a
        t.box = np.asarray(d.box_xyxy, np.float64)
        t.last_frame, t.last_camera = frame_id, camera or d.camera
        t.hits += 1
        t.unseen = 0
        t.status = "ACTIVE"
        t.max_area = max(t.max_area, self._area(t.box))

    def _state(self, t: Track, d: Detection) -> ObjectState:
        b = tuple(float(v) for v in t.box)
        cen = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        delta = None if t.prev_appearance is None else (t.appearance - t.prev_appearance)
        vis = float(np.clip(d.visibility, 0.0, 1.0))
        return ObjectState(t.track_id, t.appearance.astype(np.float32), b, cen, d.camera or t.last_camera, None, vis,
                           float(np.clip(d.quality, 0.0, 1.0)), t.mask_source,
                           None if delta is None else delta.astype(np.float32), "ACTIVE", t.last_frame, t.hits,
                           Provenance.INFERRED)

    def _state_unseen(self, t: Track) -> ObjectState:
        b = tuple(float(v) for v in t.box)
        return ObjectState(t.track_id, t.appearance.astype(np.float32), b, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2),
                           t.last_camera, None, 0.0, 0.0, t.mask_source, None, "OCCLUDED", t.last_frame, t.hits,
                           Provenance.INFERRED)


# --------------------------------------------------------------------------------------------- identity metrics
def identity_metrics(pred_ids: Sequence[Sequence[str]], gt_ids: Sequence[Sequence[int]]) -> Dict[str, float]:
    """pred_ids[t][k] / gt_ids[t][k]: per-frame list aligned by detection index k (same ordering).
    Returns identity accuracy (per-detection majority mapping) and the number of ID switches."""
    pairs = [(p, g) for pt, gt in zip(pred_ids, gt_ids) for p, g in zip(pt, gt)]
    if not pairs:
        return {"id_accuracy": float("nan"), "id_switches": 0, "n": 0}
    from collections import Counter
    cnt: Dict[int, Counter] = {}
    for p, g in pairs:
        cnt.setdefault(g, Counter())[p] += 1
    good = sum(c.most_common(1)[0][1] for c in cnt.values())
    last: Dict[int, str] = {}
    sw = 0
    for pt, gt in zip(pred_ids, gt_ids):
        for p, g in zip(pt, gt):
            if g in last and last[g] != p:
                sw += 1
            last[g] = p
    return {"id_accuracy": good / len(pairs), "id_switches": sw, "n": len(pairs)}
