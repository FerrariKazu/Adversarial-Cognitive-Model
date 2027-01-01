"""Hunyuan3D 2mini shape runner.

Code and weights live outside the repo under ``~/rhan_models/hunyuan3d_2mini/`` (``code/``,
``weights/``, ``venv/``). Run it from that venv. Nothing is vendored or redistributed, and the
output is a PREDICTED hypothesis, never evidence. The Tencent community licence does not apply in
the EU, UK or South Korea.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .generator import BaseBackend, Geometry, Hypothesis, ModelUnavailable, MODEL_ROOT, sample_surface
from .sf3d import to_rgba

HUNYUAN_CODE_REVISION = "f8db63096c8282cb27354314d896feba5ba6ff8a"      # Tencent-Hunyuan/Hunyuan3D-2
HUNYUAN_WEIGHTS_REVISION = "f90a0f7df7d5e6f71109cf333f6a95a0ae3194a6"   # tencent/Hunyuan3D-2mini
SUBFOLDER = "hunyuan3d-dit-v2-mini"


class Hunyuan3D2MiniBackend(BaseBackend):
    backend = "hunyuan3d_2mini"
    license = "Tencent community licence; does not apply in the EU, UK or South Korea"
    notes = f"Code {HUNYUAN_CODE_REVISION}, weights tencent/Hunyuan3D-2mini {HUNYUAN_WEIGHTS_REVISION}, fp16."
    weights_revision = HUNYUAN_WEIGHTS_REVISION

    def __init__(self, model_root: Optional[str | Path] = None, device: str = "cuda",
                 runner: Optional[Any] = None, steps: int = 30, octree_resolution: int = 256,
                 seed: int = 0, max_points: int = 20000):
        root = Path(model_root) if model_root is not None else (MODEL_ROOT / self.backend)
        super().__init__(model_root=root, device=device, runner=runner)
        self.code_dir, self.weights_dir = root / "code", root / "weights" / SUBFOLDER
        self.steps, self.octree_resolution = int(steps), int(octree_resolution)
        self.seed, self.max_points = int(seed), int(max_points)

    def revision_ok(self) -> bool:
        # the checkout came from a tarball of one commit, recorded beside it
        try:
            return HUNYUAN_CODE_REVISION in (self.model_root / "code.revision").read_text()
        except OSError:
            return False

    def is_available(self) -> bool:
        if self.runner is not None:
            return True
        return (self.revision_ok() and (self.weights_dir / "config.yaml").is_file()
                and (self.weights_dir / "model.fp16.safetensors").is_file())

    def generate(self, image: Any, mask: Any) -> Hypothesis:
        if self.runner is not None:
            return super().generate(image, mask)
        if not self.is_available():
            raise ModelUnavailable(f"hunyuan3d_2mini: need code at {self.code_dir} and weights at {self.weights_dir}")
        rgba = to_rgba(image, mask)
        import torch
        if str(self.code_dir) not in sys.path:
            sys.path.insert(0, str(self.code_dir))
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline   # external checkout, never vendored

        before = torch.get_default_dtype()
        torch.set_default_dtype(torch.float16)        # halves host memory while the parts are built
        try:
            pipe = Hunyuan3DDiTFlowMatchingPipeline.from_single_file(
                str(self.weights_dir / "model.fp16.safetensors"), str(self.weights_dir / "config.yaml"),
                device=self.device, dtype=torch.float16, use_safetensors=True)
        finally:
            torch.set_default_dtype(before)
        cuda = self.device.startswith("cuda")
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        mesh = pipe(image=rgba, num_inference_steps=self.steps, octree_resolution=self.octree_resolution,
                    num_chunks=8000, generator=torch.Generator(self.device).manual_seed(self.seed),
                    output_type="trimesh")[0]
        seconds = time.perf_counter() - t0
        peak = float(torch.cuda.max_memory_allocated() / (1024 * 1024)) if cuda else None
        verts, faces = np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces, dtype=int)
        del pipe
        geometry = Geometry(format="mesh", points=sample_surface(verts, faces, self.max_points),
                            vertices=verts, faces=faces,
                            metadata={"backend": self.backend, "weights_revision": self.weights_revision,
                                      "peak_vram_mb": peak, "seed": self.seed})
        return Hypothesis(geometry=geometry, backend=self.backend, runtime_seconds=seconds,
                          peak_vram_mb=peak, license=self.license, notes=self.notes)
