"""What the photo could see, where independent 3D guesses agree, and where to look next.

Agreement between two models is NOT correctness: they can share the same bias. The labels say how
much support a point has, and nothing here is evidence.

- ``seen``     visible from the photo's direction
- ``agreed``   hidden from the photo, and the second guess has surface there too
- ``disputed`` hidden from the photo, and the second guess does not
"""
from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree


def view_direction(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """Unit vector from the object towards the camera (y up, azimuth 0 = +z)."""
    a, e = np.radians(azimuth_deg), np.radians(elevation_deg)
    return np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])


def visible_from(points: np.ndarray, direction: np.ndarray, cell: float = 0.0, depth: float = 0.0,
                 normals: np.ndarray = None) -> np.ndarray:
    """Points not hidden behind others, by an orthographic depth buffer.

    With outward ``normals``, a point whose surface faces away is never visible; the depth margin
    alone cannot tell the two sides of a thin part apart.
    """
    p = np.asarray(points, float)
    extent = float(np.ptp(p, axis=0).max())
    cell, depth = cell or extent / 60, depth or extent / 10
    d = direction / np.linalg.norm(direction)
    up = np.array([0.0, 1.0, 0.0]) if abs(d[1]) < 0.95 else np.array([1.0, 0.0, 0.0])
    right = np.cross(up, d)
    right /= np.linalg.norm(right)
    up = np.cross(d, right)
    keys = np.floor(np.stack([p @ right, p @ up], 1) / cell).astype(np.int64)
    keys -= keys.min(axis=0) - 1                       # one empty cell of margin on every side
    near = p @ d
    top = np.full(keys.max(axis=0) + 2, -np.inf)
    np.maximum.at(top, (keys[:, 0], keys[:, 1]), near)
    # A sampled surface has holes: without this, points behind it show through empty cells.
    top = maximum_filter(top, size=3, mode="constant", cval=-np.inf)
    front = near >= top[keys[:, 0], keys[:, 1]] - depth
    return front if normals is None else front & (np.asarray(normals, float) @ d > 0.0)


def support_map(primary: np.ndarray, second, tolerance: float = 0.0,
                photo_view: Sequence[float] = (0.0, 0.0), normals: np.ndarray = None,
                min_agree: int = 0) -> Dict[str, Any]:
    """Label every point of ``primary``.

    ``second`` is one set of points or a list of sets, one per other guess. A hidden point is
    ``agreed`` when at least ``min_agree`` of them have surface there (default: more than half).
    ``tolerance`` and ``min_agree`` are display settings, not gate thresholds.
    """
    p = np.asarray(primary, float)
    tolerance = tolerance or float(np.ptp(p, axis=0).max()) * 0.03
    others = list(second) if isinstance(second, (list, tuple)) else [second]
    min_agree = min_agree or len(others) // 2 + 1
    if not 1 <= min_agree <= len(others):
        raise ValueError("min_agree must be between 1 and the number of other guesses")
    distances = np.stack([cKDTree(np.asarray(o, float)).query(p)[0] for o in others])
    supporters = (distances <= tolerance).sum(axis=0)
    distance = np.sort(distances, axis=0)[min_agree - 1]     # distance to the min_agree-th nearest guess
    seen = visible_from(p, view_direction(*photo_view), normals=normals)
    labels = np.where(seen, "seen", np.where(supporters >= min_agree, "agreed", "disputed"))
    fractions = {name: float((labels == name).mean()) for name in ("seen", "agreed", "disputed")}
    return {"labels": labels, "distance": distance, "seen": seen, "fractions": fractions,
            "tolerance": tolerance, "supporters": supporters, "min_agree": min_agree}


def next_best_view(points: np.ndarray, seen: np.ndarray, weights: np.ndarray,
                   azimuths: Sequence[float] = tuple(range(0, 360, 30)),
                   elevation: float = 15.0, normals: np.ndarray = None) -> Tuple[float, float]:
    """The azimuth that would reveal the most unseen weight, and that share of all unseen weight."""
    hidden = np.where(seen, 0.0, weights)
    total = float(hidden.sum()) or 1.0
    scores = [float(hidden[visible_from(points, view_direction(a, elevation), normals=normals)].sum())
              for a in azimuths]
    best = int(np.argmax(scores))
    return float(azimuths[best]), scores[best] / total
