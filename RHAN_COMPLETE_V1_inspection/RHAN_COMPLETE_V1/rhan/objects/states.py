"""Typed ObjectState construction (the W1 -> W2/W3/W4 interface) and spatial relations."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from ..core.provenance import MaskSource, Provenance
from ..core.types import CameraView, ObjectState, relative_pose_vector
from .encoder import ObjectEncoder, camera_pose_features
from .masks import MaskProvider, assert_production_safe
from .pooling import box_from_mask, centroid_from_mask, mask_pool


class ObjectPipeline:
    """patches -> mask (predicted by default) -> pooled appearance -> typed ObjectState.

    ``production=True`` (default) forbids oracle masks.  Oracle ablations construct the pipeline with
    ``oracle_ablation=True``; every state/evidence it produces then carries MaskSource.GROUND_TRUTH_ORACLE.
    """

    def __init__(self, provider: MaskProvider, side: int, encoder: Optional[ObjectEncoder] = None, oracle_ablation: bool = False,
                 mask_threshold: float = 0.5):
        assert_production_safe(provider, oracle_ablation)
        self.provider, self.side, self.encoder, self.oracle_ablation = provider, side, encoder, oracle_ablation
        self.thr = mask_threshold
        self._max_area: Dict[str, float] = {}

    @property
    def mask_source(self) -> MaskSource:
        return self.provider.source

    @torch.no_grad()
    def perceive(self, patches: np.ndarray, object_ids: Sequence[str], cameras: Sequence[Optional[CameraView]],
                 frame_ids: Optional[Sequence[int]] = None, quality: Optional[Sequence[float]] = None,
                 index: Optional[np.ndarray] = None) -> List[ObjectState]:
        x = torch.from_numpy(np.asarray(patches, np.float32))
        m = self.provider(x, self.side, index)
        pooled, empty = mask_pool(x, m)
        box, valid = box_from_mask(m, self.side, self.thr)
        cen = centroid_from_mask(m, self.side)
        area = (m > self.thr).float().mean(1)
        app = pooled if self.encoder is None else torch.from_numpy(self.encoder.embed(pooled.numpy()))
        out: List[ObjectState] = []
        for i, oid in enumerate(object_ids):
            a = float(area[i])
            mx = self._max_area[oid] = max(self._max_area.get(oid, 0.0), a)
            vis = float(np.clip(a / max(mx, 1e-6), 0.0, 1.0))        # visibility PROXY (relative mask area); UNVALIDATED
            if bool(empty[i]) or not bool(valid[i]):
                vis = 0.0
            q = 1.0 if quality is None else float(quality[i])
            cam = cameras[i]
            out.append(ObjectState(oid, app[i].numpy().astype(np.float32), tuple(float(v) for v in box[i]),
                                   (float(cen[i, 0]), float(cen[i, 1])), cam,
                                   None if cam is None else camera_pose_features(cam), vis, q, self.provider.source, None,
                                   "ACTIVE" if vis > 0 else "OCCLUDED", -1 if frame_ids is None else int(frame_ids[i]), 1,
                                   Provenance.INFERRED))
        return out


def evidence_meta_extra(state: ObjectState) -> Dict[str, str]:
    """Metadata every EvidenceRecord built from an ObjectState must carry (ledger/integrator refuse oracle-derived ones)."""
    return {"mask_source": state.mask_source.value, "object_status": state.status}


def spatial_relations(states: Sequence[ObjectState]) -> Dict[str, np.ndarray]:
    """Pairwise geometric relations between objects in one frame (all in normalised image coordinates).

    dx, dy: centroid offsets (j relative to i); log_scale: log area ratio; iou; contain: fraction of j's box inside i's.
    Directional predicates (left_of/above) are derived from dx/dy and are antisymmetric.
    """
    n = len(states)
    B = np.array([s.box_xyxy for s in states], float).reshape(n, 4)
    C = np.array([s.centroid_xy for s in states], float).reshape(n, 2)
    area = np.maximum((B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]), 1e-9)
    dx = C[None, :, 0] - C[:, None, 0]
    dy = C[None, :, 1] - C[:, None, 1]
    ix = np.maximum(np.minimum(B[:, None, 2], B[None, :, 2]) - np.maximum(B[:, None, 0], B[None, :, 0]), 0)
    iy = np.maximum(np.minimum(B[:, None, 3], B[None, :, 3]) - np.maximum(B[:, None, 1], B[None, :, 1]), 0)
    inter = ix * iy
    iou = inter / (area[:, None] + area[None] - inter)
    return {"dx": dx, "dy": dy, "log_scale": np.log(area[None] / area[:, None]), "iou": iou, "contain": inter / area[None],
            "left_of": (dx > 0).astype(float), "above": (dy > 0).astype(float)}


def view_change_descriptor(a: ObjectState, b: ObjectState) -> np.ndarray:
    """Appearance change + relative camera pose between two observations of one object (W4-Passive input)."""
    d = (b.appearance - a.appearance).astype(np.float32)
    rel = relative_pose_vector(b.camera, a.camera).astype(np.float32) if (a.camera and b.camera) else np.zeros(12, np.float32)
    return np.concatenate([d, rel])
