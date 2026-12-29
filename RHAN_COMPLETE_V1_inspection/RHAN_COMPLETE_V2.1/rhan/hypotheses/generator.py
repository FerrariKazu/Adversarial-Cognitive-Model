from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, runtime_checkable

import numpy as np

from ..core.errors import ProvenanceError
from ..core.provenance import Provenance

MODEL_ROOT = Path.home() / "rhan_models"


class ModelUnavailable(RuntimeError):
    """Raised when a backend's code or weights are not available outside the repo."""


def sample_surface(vertices: Any, faces: Any, n: int = 20000, seed: int = 0) -> np.ndarray:
    """``n`` points spread over the mesh by area, so that dense tessellation does not weigh more."""
    v, f = np.asarray(vertices, dtype=float), np.asarray(faces, dtype=int)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if area.sum() <= 0:
        raise ValueError("mesh has no surface area")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(f), n, p=area / area.sum())
    u, w = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]
    return (1 - u) * a[pick] + u * (1 - w) * b[pick] + u * w * c[pick]


def crop_foreground(image: np.ndarray, mask: np.ndarray, ratio: float = 0.85) -> np.ndarray:
    """Object cropped, centred on a grey square so it fills ``ratio`` of the side, as the models expect."""
    m = np.asarray(mask).astype(bool)
    if m.shape != image.shape[:2]:
        raise ValueError(f"mask shape {m.shape} does not match image {image.shape[:2]}")
    if not m.any():
        raise ValueError("mask is empty")
    ys, xs = np.where(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = np.where(m[y0:y1, x0:x1, None], image[y0:y1, x0:x1], 127).astype(np.uint8)
    h, w = crop.shape[:2]
    side = max(int(round(max(h, w) / ratio)), max(h, w))
    out = np.full((side, side, 3), 127, dtype=np.uint8)
    out[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = crop
    return out


@dataclass
class Geometry:
    format: str = "points"          # points | mesh | splat
    points: Optional[np.ndarray] = None
    vertices: Optional[np.ndarray] = None
    faces: Optional[np.ndarray] = None
    colors: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out = {"format": self.format}
        for name in ("points", "vertices", "faces", "colors"):
            v = getattr(self, name)
            out[name] = None if v is None else np.asarray(v).tolist()
        out["metadata"] = self.metadata
        return out

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Geometry":
        def arr(x):
            return None if x is None else np.asarray(x)
        return Geometry(d.get("format", "points"), arr(d.get("points")), arr(d.get("vertices")), arr(d.get("faces")), arr(d.get("colors")), d.get("metadata", {}))


@dataclass
class Hypothesis:
    geometry: Geometry
    label: str = "hypothesis"
    provenance: Provenance = Provenance.PREDICTED
    backend: str = "unknown"
    runtime_seconds: Optional[float] = None
    peak_vram_mb: Optional[float] = None
    license: Optional[str] = None
    notes: Optional[str] = None

    def __post_init__(self) -> None:
        prov = self.provenance
        if not isinstance(prov, Provenance):
            try:
                prov = Provenance(prov)
            except (ValueError, TypeError) as ex:
                raise ProvenanceError(f"hypothesis provenance must be PREDICTED, got {prov!r}") from ex
            self.provenance = prov
        if prov != Provenance.PREDICTED:
            raise ProvenanceError(
                f"a hypothesis must have PREDICTED provenance, got {prov.value}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "provenance": self.provenance.value,
            "backend": self.backend,
            "geometry": self.geometry.to_dict(),
            "runtime_seconds": self.runtime_seconds,
            "peak_vram_mb": self.peak_vram_mb,
            "license": self.license,
            "notes": self.notes,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Hypothesis":
        prov = d.get("provenance", "PREDICTED")
        try:
            prov = Provenance(prov)
        except (ValueError, TypeError) as ex:
            raise ProvenanceError(f"hypothesis provenance must be PREDICTED, got {prov!r}") from ex
        if prov != Provenance.PREDICTED:
            raise ProvenanceError(f"a hypothesis must have PREDICTED provenance, got {prov.value}")
        return Hypothesis(Geometry.from_dict(d.get("geometry", {})), d.get("label", "hypothesis"),
                          prov, d.get("backend", "unknown"),
                          d.get("runtime_seconds"), d.get("peak_vram_mb"), d.get("license"), d.get("notes"))


@runtime_checkable
class HypothesisGenerator(Protocol):
    backend: str

    def generate(self, image: Any, mask: Any) -> Hypothesis:
        ...

    def __call__(self, image: Any, mask: Any) -> Hypothesis:
        ...


class BaseBackend:
    backend = "base"
    license = "unknown"
    notes = ""

    def __init__(self, model_root: Optional[str | Path] = None, device: str = "cuda", runner: Optional[Callable[[Any, Any], Geometry]] = None):
        self.model_root = Path(model_root) if model_root is not None else (MODEL_ROOT / self.backend)
        self.device = device
        self.runner = runner

    def is_available(self) -> bool:
        return self.model_root.exists() and (self.runner is not None)

    def generate(self, image: Any, mask: Any) -> Hypothesis:
        if not self.is_available():
            raise ModelUnavailable(f"{self.backend}: model code/weights not available at {self.model_root}; install outside the repo")
        t0 = time.perf_counter()
        if self.runner is None:
            raise ModelUnavailable(f"{self.backend}: no inference runner configured")
        geom = self.runner(image, mask)
        dt = time.perf_counter() - t0
        return Hypothesis(geometry=geom, backend=self.backend, runtime_seconds=dt, peak_vram_mb=None, license=self.license, notes=self.notes)

    def __call__(self, image: Any, mask: Any) -> Hypothesis:
        return self.generate(image, mask)


class Hunyuan3D2MiniBackend(BaseBackend):
    backend = "hunyuan3d_2mini"
    license = "Tencent community licence; does not apply in the EU, UK or South Korea"
    notes = "Regional licence restriction: not applicable in the EU, UK or South Korea."


class WorldTracingBackend(BaseBackend):
    backend = "world_tracing_r107"
    license = "CC BY-NC-ND 4.0 (non-commercial research only)"
    notes = ("External checkout, unmodified. README command: python examples/infer_rgba.py "
             "--image <image> --ckpt r107 --config r107 --out <out>. Authors tested on 80 GB cards.")


from .triposr import TripoSRBackend  # noqa: E402,F401  (real runner, external code/weights)
from .sf3d import StableFast3DBackend  # noqa: E402,F401  (real runner, external code/weights)
