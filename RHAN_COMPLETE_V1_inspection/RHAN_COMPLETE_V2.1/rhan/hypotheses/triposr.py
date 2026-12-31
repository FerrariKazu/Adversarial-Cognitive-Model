"""TripoSR runner (Round 12).

Code and weights live outside the repo under ``~/rhan_models/triposr/``.
This module checks the pinned code revision and local weight files, then calls
the external ``tsr`` package in-process. Nothing is vendored or copied.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .generator import (BaseBackend, Geometry, Hypothesis, ModelUnavailable, MODEL_ROOT, crop_foreground,
                        sample_surface)

TRIPOSR_REVISION = "107cefdc244c39106fa830359024f6a2f1c78871"
TRIPOSR_WEIGHTS_REVISION = "5b521936b01fbe1890f6f9baed0254ab6351c04a"


def marching_cubes_for_triposr(volume: Any, level: float) -> Any:
    """Marching cubes with the axis order TripoSR expects (it reverses the vertices itself).

    Used instead of whatever ``torchmcubes`` is installed: a CPU stand-in that returned plain index
    order silently mirrored every mesh.
    """
    import torch
    from skimage.measure import marching_cubes
    verts, faces, _, _ = marching_cubes(volume.detach().cpu().numpy().astype(np.float32), level=float(level))
    return (torch.from_numpy(np.ascontiguousarray(verts[:, ::-1])),
            torch.from_numpy(np.ascontiguousarray(faces[:, ::-1]).astype(np.int64)))


class TripoSRBackend(BaseBackend):
    backend = "triposr"
    license = "MIT"
    notes = "Code revision 107cefdc244c39106fa830359024f6a2f1c78871, weights stabilityai/TripoSR revision 5b521936b01fbe1890f6f9baed0254ab6351c04a (MIT)."
    code_revision = TRIPOSR_REVISION
    weights_revision = TRIPOSR_WEIGHTS_REVISION

    def __init__(self, model_root: Optional[str | Path] = None, device: str = "cuda:0",
                 runner: Optional[Any] = None, chunk_size: int = 4096, mc_resolution: int = 256,
                 max_points: int = 20000):
        root = Path(model_root) if model_root is not None else (MODEL_ROOT / self.backend)
        super().__init__(model_root=root, device=device, runner=runner)
        self.code_dir = root / "code"
        self.weights_dir = root / "weights"
        self.chunk_size = int(chunk_size)
        self.mc_resolution = int(mc_resolution)
        self.max_points = int(max_points)
        self._model = None

    def revision_ok(self) -> bool:
        try:
            out = subprocess.run(
                ["git", "-C", str(self.code_dir), "rev-parse", "HEAD"],
                capture_output=True, text=True, check=False,
            )
            return out.returncode == 0 and out.stdout.strip() == self.code_revision
        except Exception:
            return False

    def weights_ok(self) -> bool:
        return (self.weights_dir / "config.yaml").is_file() and (self.weights_dir / "model.ckpt").is_file()

    def is_available(self) -> bool:
        if self.runner is not None:
            return True
        return self.code_dir.is_dir() and self.revision_ok() and self.weights_ok()

    def _load_model(self):
        if self._model is not None:
            return self._model
        if not self.is_available():
            raise ModelUnavailable(
                f"triposr: pinned code revision {self.code_revision} or local weights at {self.weights_dir} are not available")
        if str(self.code_dir) not in sys.path:
            sys.path.insert(0, str(self.code_dir))
        from tsr.system import TSR  # external checkout, never vendored
        model = TSR.from_pretrained(
            str(self.weights_dir), config_name="config.yaml", weight_name="model.ckpt")
        model.renderer.set_chunk_size(self.chunk_size)
        model.to(self.device)
        model.eval()
        model.set_marching_cubes_resolution(self.mc_resolution)
        model.isosurface_helper.mc_func = marching_cubes_for_triposr
        self._model = model
        return model

    def _preprocess(self, image: Any, mask: Any) -> Any:
        from PIL import Image
        if isinstance(image, (str, Path)):
            arr = np.array(Image.open(image).convert("RGB"))
        elif isinstance(image, Image.Image):
            arr = np.array(image.convert("RGB"))
        else:
            arr = np.asarray(image)
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            arr = arr[:, :, :3].astype(np.uint8)
        if mask is None and isinstance(image, (str, Path, Image.Image)):
            src = Image.open(image) if isinstance(image, (str, Path)) else image
            if "A" in src.getbands():
                alpha = np.array(src.getchannel("A")) > 127
                if not alpha.all():
                    mask = alpha
        if mask is not None:
            m = np.asarray(mask)
            arr = crop_foreground(arr, m[:, :, 0] if m.ndim == 3 else m)
        return Image.fromarray(arr)

    def _infer(self, image: Any, mask: Any) -> Geometry:
        import torch
        model = self._load_model()
        pil = self._preprocess(image, mask)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.no_grad():
            scene_codes = model([pil], device=self.device)
            meshes = model.extract_mesh(scene_codes, True, resolution=self.mc_resolution)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            self.last_peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        self.last_infer_seconds = time.perf_counter() - t0
        mesh = meshes[0]
        verts = np.asarray(mesh.vertices, dtype=float)
        faces = np.asarray(mesh.faces, dtype=int)
        colors = None
        try:
            vc = mesh.visual.vertex_colors
            if vc is not None:
                colors = np.asarray(vc)[:, :3]
        except Exception:
            colors = None
        return Geometry(
            format="mesh",
            points=sample_surface(verts, faces, self.max_points),
            vertices=verts,
            faces=faces,
            colors=colors,
            metadata={
                "backend": self.backend,
                "code_revision": self.code_revision,
                "weights_revision": self.weights_revision,
                "peak_vram_mb": getattr(self, "last_peak_vram_mb", None),
            },
        )

    def generate(self, image: Any, mask: Any) -> Hypothesis:
        if self.runner is not None:
            return super().generate(image, mask)
        if not self.is_available():
            raise ModelUnavailable(self._unavailable_message())
        t0 = time.perf_counter()
        geom = self._infer(image, mask)
        dt = time.perf_counter() - t0
        return Hypothesis(
            geometry=geom,
            backend=self.backend,
            runtime_seconds=dt,
            peak_vram_mb=getattr(self, "last_peak_vram_mb", None),
            license=self.license,
            notes=self.notes,
        )

    def _unavailable_message(self) -> str:
        return (f"triposr: need pinned checkout {self.code_revision} at {self.code_dir} "
                f"and weights at {self.weights_dir}; install outside the repo")
