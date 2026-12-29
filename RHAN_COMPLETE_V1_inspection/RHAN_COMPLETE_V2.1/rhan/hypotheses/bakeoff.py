from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

METRIC = "chamfer_distance"
ALIGNMENT = "rigid ICP on observed region before scoring; occluded mask from ground truth"


def _points(obj: Any) -> np.ndarray:
    if isinstance(obj, np.ndarray):
        a = obj
    elif isinstance(obj, dict):
        a = obj.get("points", obj.get("vertices"))
    else:
        a = getattr(obj, "points", getattr(obj, "vertices", None))
    if a is None:
        return np.zeros((0, 3), dtype=float)
    a = np.asarray(a, dtype=float)
    if a.ndim == 1:
        a = a.reshape(-1, 3)
    return a


def _nearest(query: np.ndarray, ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Distance and index of the nearest ``ref`` point for every ``query`` point, without a full matrix."""
    try:
        from scipy.spatial import cKDTree
        d, i = cKDTree(ref).query(query)
        return np.asarray(d), np.asarray(i)
    except ImportError:
        dist, idx = np.empty(len(query)), np.empty(len(query), dtype=int)
        for s in range(0, len(query), 512):
            block = np.linalg.norm(query[s:s + 512, None, :] - ref[None, :, :], axis=2)
            idx[s:s + 512] = block.argmin(1)
            dist[s:s + 512] = block.min(1)
        return dist, idx


def _fit(source: np.ndarray, target: np.ndarray, allow_scale: bool) -> Tuple[float, np.ndarray, np.ndarray]:
    """Scale (1 unless allowed), rotation and shift mapping source onto target; no reflection."""
    cs, ct = source.mean(axis=0), target.mean(axis=0)
    u, sing, vt = np.linalg.svd((source - cs).T @ (target - ct))
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    diag = np.array([1.0, 1.0, sign])
    r = vt.T @ np.diag(diag) @ u.T
    scale = 1.0
    if allow_scale:
        var = float(((source - cs) ** 2).sum())
        if var > 0:
            scale = float((sing * diag).sum() / var)
    return scale, r, ct - scale * r @ cs


def _icp(p: np.ndarray, target: np.ndarray, iterations: int, tol: float, allow_scale: bool) -> np.ndarray:
    for _ in range(int(iterations)):
        _, nn = _nearest(target, p)
        if len(np.unique(nn)) < 3:
            break
        scale, r, t = _fit(p[nn], target, allow_scale)
        new_p = scale * (p @ r.T) + t
        delta = float(np.max(np.linalg.norm(new_p - p, axis=1)))
        p = new_p
        if delta < tol:
            break
    return p


def _cube_rotations() -> List[np.ndarray]:
    """The 24 proper rotations of a cube: starting poses for models with different up and front axes."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            m = np.zeros((3, 3))
            m[np.arange(3), perm] = signs
            if np.linalg.det(m) > 0:
                out.append(m)
    return out


def align_rigid(pred: Any, gt: Any, observed_mask: Optional[np.ndarray] = None,
                iterations: int = 50, tol: float = 1e-9, allow_scale: bool = False,
                rotation_starts: bool = False) -> np.ndarray:
    """ICP that aligns ``pred`` to the observed part of ``gt``; hidden ground truth is never used.

    ``observed_mask`` selects observed ground-truth points (True = observed); None means all.
    Defaults are rigid from the given pose. Single-image 3D models return arbitrary units and
    axes, so comparing them needs ``allow_scale`` (one uniform factor) and ``rotation_starts``
    (the start with the lowest observed-region error wins).
    """
    p = _points(pred).copy()
    g = _points(gt)
    if len(p) == 0 or len(g) == 0:
        return p
    if observed_mask is None:
        obs_idx = np.arange(len(g))
    else:
        m = np.asarray(observed_mask)
        if m.dtype == bool:
            m = m.reshape(-1)
            if m.shape[0] != len(g):
                raise ValueError("observed_mask must have one entry per ground-truth point")
            obs_idx = np.where(m)[0]
        else:
            obs_idx = m.astype(int).reshape(-1)
            obs_idx = obs_idx[(obs_idx >= 0) & (obs_idx < len(g))]
    if len(obs_idx) < 3:
        return p
    target = g[obs_idx]
    if not (allow_scale or rotation_starts):
        return _icp(p, target, iterations, tol, False)

    centred = p - p.mean(axis=0)
    size = 1.0
    if allow_scale:
        radius = float(np.sqrt((centred ** 2).sum(1).mean()))
        if radius > 0:
            size = float(np.sqrt(((target - target.mean(0)) ** 2).sum(1).mean())) / radius
    best, best_error = p, float("inf")
    for rot in (_cube_rotations() if rotation_starts else [np.eye(3)]):
        for factor in ((1.0, 1.4) if allow_scale else (1.0,)):
            start = (centred @ rot.T) * size * factor + target.mean(axis=0)
            cand = _icp(start, target, iterations, tol, allow_scale)
            error = float(_nearest(target, cand)[0].mean())
            if error < best_error:
                best, best_error = cand, error
    return best


def chamfer_distance(pred: Any, gt: Any, mask: Optional[np.ndarray] = None) -> float:
    """Symmetric Chamfer distance.

    Without ``mask`` the metric uses all ground-truth points. With ``mask`` (True
    = occluded ground-truth points) both directions are defined on the occluded
    region:

    * gt->pred: each occluded ground-truth point to its nearest predicted point;
    * pred->gt: each predicted point whose nearest full ground-truth point is
      occluded, to its nearest occluded ground-truth point.

    The second direction therefore does not penalise predicted points that
    belong to the visible region, and a perfect full-object prediction scores 0.
    """
    p = _points(pred)
    full_g = _points(gt)
    if len(p) == 0 or len(full_g) == 0:
        return float("inf")
    if mask is None:
        g = full_g
        d_pg, _ = _nearest(p, g)
        d_gp, _ = _nearest(g, p)
        return float(np.mean(d_pg) + np.mean(d_gp))

    m = np.asarray(mask)
    if m.dtype == bool:
        m = m.reshape(-1)
        if m.shape[0] != len(full_g):
            raise ValueError("mask must have one entry per ground-truth point")
        occ_bool = m
    else:
        idx = m.astype(int).reshape(-1)
        occ_bool = np.zeros(len(full_g), dtype=bool)
        idx = idx[(idx >= 0) & (idx < len(full_g))]
        occ_bool[idx] = True
    g_occ = full_g[occ_bool]
    if len(g_occ) == 0:
        return float("nan")

    # gt->pred on the occluded region
    d_gp, _ = _nearest(g_occ, p)
    # pred->gt: keep predicted points assigned to the occluded region
    _, nearest_gt = _nearest(p, full_g)
    p_occ = p[occ_bool[nearest_gt]]
    if len(p_occ) == 0:
        d_pg_mean = 0.0
    else:
        d_pg, _ = _nearest(p_occ, g_occ)
        d_pg_mean = float(np.mean(d_pg))
    return float(d_pg_mean + np.mean(d_gp))


@dataclass
class BackendScore:
    backend: str
    full_object: float
    occluded_region: float
    runtime_seconds: Optional[float] = None
    peak_vram_mb: Optional[float] = None
    passed: Optional[bool] = None
    aligned: bool = False


@dataclass
class BakeoffReport:
    metric: str = METRIC
    alignment: str = ALIGNMENT
    scores: List[BackendScore] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric": self.metric,
            "alignment": self.alignment,
            "scores": [vars(s) for s in self.scores],
        }

    def ranking(self) -> List[BackendScore]:
        return sorted(self.scores, key=lambda s: (np.isnan(s.occluded_region), s.occluded_region))


def bakeoff(predictions: Dict[str, Any], ground_truth: Any, occlusion_mask: Optional[np.ndarray] = None,
            runtimes: Optional[Dict[str, float]] = None, vram: Optional[Dict[str, float]] = None, allow_scale: bool = False,
            rotation_starts: bool = False) -> BakeoffReport:
    rep = BakeoffReport()
    if allow_scale or rotation_starts:
        rep.alignment = (f"ICP on observed region before scoring (uniform scale: {allow_scale}, "
                         f"24 rotation starts: {rotation_starts}); occluded mask from ground truth")
    gt = _points(ground_truth)
    if occlusion_mask is None:
        observed_mask = None
    else:
        m = np.asarray(occlusion_mask)
        if m.dtype == bool:
            observed_mask = ~m.reshape(-1)
        else:
            observed_mask = np.ones(len(gt), dtype=bool)
            observed_mask[np.asarray(m, dtype=int).reshape(-1)] = False
    for backend, hyp in predictions.items():
        geom = hyp.geometry if hasattr(hyp, "geometry") else hyp
        aligned = align_rigid(geom, gt, observed_mask, allow_scale=allow_scale,
                              rotation_starts=rotation_starts)
        full = chamfer_distance(aligned, gt)
        occ = chamfer_distance(aligned, gt, occlusion_mask) if occlusion_mask is not None else float("nan")
        rep.scores.append(BackendScore(
            backend=backend,
            full_object=full,
            occluded_region=occ,
            runtime_seconds=None if runtimes is None else runtimes.get(backend),
            peak_vram_mb=None if vram is None else vram.get(backend),
            aligned=True,
        ))
    return rep
