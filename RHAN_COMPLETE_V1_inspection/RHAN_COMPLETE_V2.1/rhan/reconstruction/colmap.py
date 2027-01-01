"""Read a COLMAP binary model and put it in a y-up, unit-sized frame for the viewer."""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

_N_PARAMS = {0: 3, 1: 4}          # SIMPLE_PINHOLE, PINHOLE: undistorted images only


def _read(f, fmt: str):
    size = struct.calcsize("<" + fmt)
    data = f.read(size)
    if len(data) != size:
        raise ValueError("truncated COLMAP file")
    return struct.unpack("<" + fmt, data)


def quat_to_rotation(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_model(folder: str | Path) -> Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray]:
    """-> (views sorted by name with world-to-camera R, t and intrinsics K), points, colours."""
    folder = Path(folder)
    cameras = {}
    with open(folder / "cameras.bin", "rb") as f:
        for _ in range(_read(f, "Q")[0]):
            cid, model, width, height = _read(f, "iiQQ")
            if model not in _N_PARAMS:
                raise ValueError(f"camera model {model} is not a pinhole: undistort the images first")
            p = _read(f, "d" * _N_PARAMS[model])
            fx, fy, cx, cy = (p[0], p[0], p[1], p[2]) if model == 0 else p
            cameras[cid] = (width, height, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]))
    views = []
    with open(folder / "images.bin", "rb") as f:
        for _ in range(_read(f, "Q")[0]):
            values = _read(f, "idddddddi")
            name = b""
            while (c := f.read(1)) not in (b"\x00", b""):
                name += c
            f.seek(24 * _read(f, "Q")[0], 1)
            width, height, K = cameras[values[8]]
            views.append({"name": name.decode(), "R": quat_to_rotation(values[1:5]),
                          "t": np.array(values[5:8]), "K": K.copy(), "width": width, "height": height})
    points, colours = [], []
    with open(folder / "points3D.bin", "rb") as f:
        for _ in range(_read(f, "Q")[0]):
            values = _read(f, "QdddBBBd")
            points.append(values[1:4])
            colours.append(values[4:7])
            f.seek(8 * _read(f, "Q")[0], 1)
    return sorted(views, key=lambda v: v["name"]), np.array(points), np.array(colours, dtype=np.uint8)


def to_viewer_frame(views: List[Dict[str, Any]], points: np.ndarray):
    """Rotate so the cameras' average up is +y, centre on the points, camera distance about 1.

    A similarity transform: every photo still projects to exactly the same pixels. The scale is
    arbitrary (COLMAP has no metres).
    """
    centres = np.array([-v["R"].T @ v["t"] for v in views])
    up = -np.mean([v["R"][1] for v in views], axis=0)            # COLMAP's image y points down
    up /= np.linalg.norm(up)
    axis, cos = np.cross(up, [0.0, 1.0, 0.0]), float(up[1])
    if np.linalg.norm(axis) < 1e-8:
        A = np.eye(3) if cos > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        A = np.eye(3) + k + k @ k / (1 + cos)
    centre = np.median(points, axis=0)
    scale = 1.0 / float(np.median(np.linalg.norm(centres - centre, axis=1)))
    moved = []
    for v, c in zip(views, centres):
        R = v["R"] @ A.T
        moved.append({**v, "R": R, "t": -R @ (scale * A @ (c - centre))})
    return moved, scale * (points - centre) @ A.T
