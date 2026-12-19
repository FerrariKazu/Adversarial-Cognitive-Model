"""Geometry backends for the replay viewer (D-061).

Geometry is DECORATION in RHAN: a point cloud shown beside the evidence so a person can see where the cameras were and what has been looked at.  It is never evidence, never enters the
ledger and never changes a belief or a decision.  Every layer therefore carries a ``provenance`` label the viewer prints:

    OBSERVED_GEOMETRY        points measured by a sensor or shipped with the dataset (a CO3D point cloud, a depth-camera fusion)
    RECONSTRUCTED            output of a multi-view reconstruction model (for example LoopMap, read from its COLMAP export): a model's estimate, shown as such
    SYNTHETIC_PLACEHOLDER    generated here so the viewer can be shown without any real geometry: a shape, not a measurement

Backends:
    NullBackend          no geometry (the viewer shows cameras, belief and the ledger only)
    SyntheticBackend     seeded placeholder shape; labelled SYNTHETIC_PLACEHOLDER
    PointCloudBackend    points (and colours) you already have as arrays
    PlyBackend           an ASCII or binary-little-endian .ply with x y z [red green blue]
    ColmapBackend        a COLMAP text model (``points3D.txt``): what LoopMap exports; the reconstruction itself is run by the user, not here

Running LoopMap itself is outside this module: its weights are gated and its Python API is not something this repository can exercise offline, so the supported hand-off is its COLMAP
export.  ``ColmapBackend`` reads that export.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol, Sequence

import numpy as np

from ..core.errors import ConfigError, RHANError

PROVENANCES = ("OBSERVED_GEOMETRY", "RECONSTRUCTED", "SYNTHETIC_PLACEHOLDER")


class GeometryError(RHANError):
    """A geometry file is malformed or unsupported."""


@dataclass(frozen=True)
class GeometryLayer:
    points: np.ndarray                       # (N, 3) float32, the viewer's world frame
    colors: Optional[np.ndarray]             # (N, 3) uint8 or None
    label: str
    provenance: str
    backend: str
    note: str = ""
    license_tag: str = ""
    cameras: Optional[Any] = None

    def __post_init__(self):
        p = np.asarray(self.points)
        if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
            raise GeometryError("points must be a finite (N, 3) array")
        if self.colors is not None and np.asarray(self.colors).shape != p.shape:
            raise GeometryError("colors must have the same shape as points")
        if self.provenance not in PROVENANCES:
            raise ConfigError(f"provenance must be one of {PROVENANCES}")

    def downsample(self, max_points: int, seed: int = 0) -> "GeometryLayer":
        n = len(self.points)
        if n <= max_points:
            return self
        idx = np.sort(np.random.default_rng(seed).choice(n, max_points, replace=False))
        return GeometryLayer(np.asarray(self.points)[idx], None if self.colors is None else np.asarray(self.colors)[idx], self.label, self.provenance, self.backend,
                             (self.note + " " if self.note else "") + f"(downsampled {n} -> {max_points})", self.license_tag, None)


class GeometryBackend(Protocol):
    name: str

    def layer(self) -> Optional[GeometryLayer]: ...


class NullBackend:
    name = "null"

    def layer(self) -> Optional[GeometryLayer]:
        return None


class SyntheticBackend:
    """A seeded placeholder shape (a lumpy ellipsoid or a box).  It is a stand-in so the viewer can run without a reconstruction model; it says nothing about the real part."""
    name = "synthetic"

    def __init__(self, shape: str = "ellipsoid", n: int = 3000, seed: int = 0, size: float = 0.35):
        if shape not in ("ellipsoid", "box"):
            raise ConfigError("shape is 'ellipsoid' or 'box'")
        self.shape, self.n, self.seed, self.size = shape, int(n), int(seed), float(size)

    def layer(self) -> GeometryLayer:
        rng = np.random.default_rng(self.seed)
        if self.shape == "ellipsoid":
            v = rng.normal(size=(self.n, 3))
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            bump = 1.0 + 0.12 * np.sin(5 * v[:, 0]) * np.cos(4 * v[:, 1])
            pts = v * np.array([1.0, 0.8, 0.6]) * bump[:, None] * self.size
        else:
            pts = rng.uniform(-1, 1, size=(self.n, 3))
            face = rng.integers(0, 3, self.n)
            pts[np.arange(self.n), face] = np.sign(pts[np.arange(self.n), face])
            pts = pts * np.array([1.0, 0.7, 0.5]) * self.size
        col = np.clip(150 + 60 * (pts / (self.size + 1e-9)), 0, 255).astype(np.uint8)
        return GeometryLayer(pts.astype(np.float32), col, "placeholder shape (not the real part)", "SYNTHETIC_PLACEHOLDER", self.name,
                             "generated so the viewer can be shown without a reconstruction model; carries no information about the object")


class PointCloudBackend:
    name = "pointcloud"

    def __init__(self, points, colors=None, *, provenance: str = "OBSERVED_GEOMETRY", label: str = "point cloud", note: str = ""):
        self._layer = GeometryLayer(np.asarray(points, np.float32), None if colors is None else np.asarray(colors, np.uint8), label, provenance, self.name, note)

    def layer(self) -> GeometryLayer:
        return self._layer


_PLY_TYPES = {"char": "b", "int8": "b", "uchar": "B", "uint8": "B", "short": "h", "int16": "h", "ushort": "H", "uint16": "H", "int": "i", "int32": "i",
              "uint": "I", "uint32": "I", "float": "f", "float32": "f", "double": "d", "float64": "d"}


def read_ply(path: str | Path):
    """Vertices of a .ply (ascii or binary_little_endian) as (points float32, colors uint8 or None).  Faces and other elements are ignored."""
    raw = Path(path).read_bytes()
    end = raw.find(b"end_header")
    if end < 0:
        raise GeometryError("not a PLY file (no end_header)")
    nl = raw.find(b"\n", end)
    header = raw[:end].decode("ascii", "replace").splitlines()
    body = raw[nl + 1:]
    fmt, elements = None, []
    for line in header:
        t = line.split()
        if not t:
            continue
        if t[0] == "format":
            fmt = t[1]
        elif t[0] == "element":
            elements.append([t[1], int(t[2]), []])
        elif t[0] == "property" and elements:
            if t[1] == "list":
                elements[-1][2].append(("list", t[-1], t[2], t[3]))
            else:
                elements[-1][2].append((t[2], _PLY_TYPES.get(t[1]), None, None))
    if fmt not in ("ascii", "binary_little_endian"):
        raise GeometryError(f"unsupported PLY format {fmt!r}")
    if not elements or elements[0][0] != "vertex":
        raise GeometryError("the first PLY element must be 'vertex'")
    _, n, props = elements[0]
    names = [p[0] if p[0] != "list" else p[1] for p in props]
    if any(p[0] == "list" for p in props):
        raise GeometryError("list properties on vertices are not supported")
    if not {"x", "y", "z"} <= set(names):
        raise GeometryError("vertices need x, y, z")
    if fmt == "ascii":
        rows = [ln.split() for ln in body.decode("ascii", "replace").splitlines()[:n]]
        if len(rows) < n:
            raise GeometryError("truncated PLY body")
        arr = {nm: np.array([float(r[i]) for r in rows]) for i, nm in enumerate(names)}
    else:
        fmts = "<" + "".join(p[1] for p in props)
        size = struct.calcsize(fmts)
        if len(body) < n * size:
            raise GeometryError("truncated PLY body")
        dt = np.dtype([(nm, "<" + p[1]) for nm, p in zip(names, props)])
        data = np.frombuffer(body, dtype=dt, count=n)
        arr = {nm: data[nm].astype(np.float64) for nm in names}
    pts = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float32)
    cols = np.stack([arr["red"], arr["green"], arr["blue"]], 1).astype(np.uint8) if {"red", "green", "blue"} <= set(names) else None
    return pts, cols


class PlyBackend:
    name = "ply"

    def __init__(self, path: str | Path, *, provenance: str = "OBSERVED_GEOMETRY", label: Optional[str] = None, max_points: int = 20000, seed: int = 0):
        self.path, self.provenance, self.label, self.max_points, self.seed = Path(path), provenance, label or Path(path).name, max_points, seed

    def layer(self) -> GeometryLayer:
        pts, cols = read_ply(self.path)
        return GeometryLayer(pts, cols, self.label, self.provenance, self.name, f"read from {self.path.name}").downsample(self.max_points, self.seed)


class ColmapBackend:
    """Reads ``points3D.txt`` from a COLMAP text model (the export LoopMap offers).  The points are a model's estimate: provenance RECONSTRUCTED."""
    name = "colmap"

    def __init__(self, model_dir: str | Path, *, label: str = "multi-view reconstruction (model estimate)", max_points: int = 20000, seed: int = 0, max_error: Optional[float] = None):
        self.dir, self.label, self.max_points, self.seed, self.max_error = Path(model_dir), label, max_points, seed, max_error

    def layer(self) -> GeometryLayer:
        f = self.dir / "points3D.txt"
        if not f.exists():
            raise GeometryError(f"{f} not found (export the reconstruction as a COLMAP text model)")
        pts, cols = [], []
        for ln in f.read_text(encoding="utf-8").splitlines():
            if not ln or ln.startswith("#"):
                continue
            t = ln.split()
            if len(t) < 8:
                raise GeometryError("malformed points3D.txt line: " + ln[:60])
            if self.max_error is not None and float(t[7]) > self.max_error:
                continue
            pts.append([float(t[1]), float(t[2]), float(t[3])])
            cols.append([int(t[4]), int(t[5]), int(t[6])])
        if not pts:
            raise GeometryError("points3D.txt holds no points")
        return GeometryLayer(np.array(pts, np.float32), np.array(cols, np.uint8), self.label, "RECONSTRUCTED", self.name,
                             f"read from {self.dir.name}/points3D.txt").downsample(self.max_points, self.seed)


def recenter(layer: GeometryLayer, target_radius: float = 0.4):
    """Centre a layer on its median and scale it so 95% of points lie within ``target_radius``.  Returns ``(layer, centre, scale)``: the cameras must get the same transform
    (``(x - centre) * scale``) to stay consistent with the points."""
    p = np.asarray(layer.points, np.float64)
    c = np.median(p, 0)
    r = float(np.quantile(np.linalg.norm(p - c, axis=1), 0.95)) or 1.0
    k = target_radius / r
    cams = layer.cameras
    if isinstance(cams, dict):
        cams = dict(cams)
        if "camera_to_world" in cams:
            a = np.asarray(cams["camera_to_world"], np.float64).copy()
            if a.ndim == 3:
                a[:, :3, 3] = (a[:, :3, 3] - c) * k
            cams["camera_to_world"] = a
        if "points" in cams:
            a = np.asarray(cams["points"], np.float64)
            cams["points"] = ((a - c) * k)
    return GeometryLayer(((p - c) * k).astype(np.float32), layer.colors, layer.label, layer.provenance, layer.backend, layer.note, layer.license_tag, cams), c, k
