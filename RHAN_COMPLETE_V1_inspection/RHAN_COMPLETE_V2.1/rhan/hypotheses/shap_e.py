"""Shap-E image-to-3D runner (OpenAI, MIT) through diffusers.

Weights live outside the repo under ``~/rhan_models/shap_e/weights`` and are run from that venv.
The output is a PREDICTED hypothesis, never evidence.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .generator import BaseBackend, Geometry, Hypothesis, ModelUnavailable, MODEL_ROOT, sample_surface
from .sf3d import to_rgba

SHAP_E_WEIGHTS_REVISION = "0e0aba80f08d368aaf6af9cb93583707481cc29b"   # openai/shap-e-img2img


class ShapEBackend(BaseBackend):
    backend = "shap_e"
    license = "MIT"
    notes = f"openai/shap-e-img2img {SHAP_E_WEIGHTS_REVISION}, fp16."
    weights_revision = SHAP_E_WEIGHTS_REVISION

    def __init__(self, model_root: Optional[str | Path] = None, device: str = "cuda",
                 runner: Optional[Any] = None, steps: int = 64, guidance: float = 3.0,
                 frame_size: int = 128, seed: int = 0, max_points: int = 20000):
        root = Path(model_root) if model_root is not None else (MODEL_ROOT / self.backend)
        super().__init__(model_root=root, device=device, runner=runner)
        self.weights_dir = root / "weights"
        self.steps, self.guidance = int(steps), float(guidance)
        self.frame_size, self.seed, self.max_points = int(frame_size), int(seed), int(max_points)

    def revision_ok(self) -> bool:
        try:
            info = json.loads((self.model_root / "revision.json").read_text())
        except (OSError, ValueError):
            return False
        return SHAP_E_WEIGHTS_REVISION in json.dumps(info)

    def is_available(self) -> bool:
        if self.runner is not None:
            return True
        return self.revision_ok() and (self.weights_dir / "model_index.json").is_file()

    def generate(self, image: Any, mask: Any) -> Hypothesis:
        if self.runner is not None:
            return super().generate(image, mask)
        if not self.is_available():
            raise ModelUnavailable(f"shap_e: need weights at {self.weights_dir} at revision {SHAP_E_WEIGHTS_REVISION}")
        from PIL import Image
        import torch
        from diffusers import ShapEImg2ImgPipeline
        from diffusers.pipelines.shap_e.renderer import ShapERenderer

        rgba = to_rgba(image, mask)
        white = Image.new("RGB", rgba.size, (255, 255, 255))     # the model was shown plain backgrounds
        white.paste(rgba, mask=rgba.getchannel("A"))
        cuda = self.device.startswith("cuda")
        # "shap_e_renderer" (a .bin, loaded with weights_only) holds the mesh tables that "renderer" lacks.
        load = dict(torch_dtype=torch.float16, local_files_only=True)
        renderer = ShapERenderer.from_pretrained(str(self.weights_dir / "shap_e_renderer"), **load)
        pipe = ShapEImg2ImgPipeline.from_pretrained(str(self.weights_dir), variant="fp16",
                                                    shap_e_renderer=renderer, **load).to(self.device)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        mesh = pipe(white, guidance_scale=self.guidance, num_inference_steps=self.steps,
                    frame_size=self.frame_size, output_type="mesh",
                    generator=torch.Generator(self.device).manual_seed(self.seed)).images[0]
        seconds = time.perf_counter() - t0
        peak = float(torch.cuda.max_memory_allocated() / (1024 * 1024)) if cuda else None
        verts = mesh.verts.detach().float().cpu().numpy().astype(float)
        faces = mesh.faces.detach().cpu().numpy().astype(int)
        verts = np.stack([verts[:, 0], verts[:, 2], -verts[:, 1]], 1)     # Shap-E is z-up; y-up like SF3D
        colors = None
        if all(k in mesh.vertex_channels for k in "RGB"):
            stacked = np.stack([mesh.vertex_channels[k].detach().float().cpu().numpy() for k in "RGB"], 1)
            colors = np.clip(stacked * 255, 0, 255).astype(np.uint8)
        del pipe
        geometry = Geometry(format="mesh", points=sample_surface(verts, faces, self.max_points),
                            vertices=verts, faces=faces, colors=colors,
                            metadata={"backend": self.backend, "weights_revision": self.weights_revision,
                                      "peak_vram_mb": peak, "seed": self.seed})
        return Hypothesis(geometry=geometry, backend=self.backend, runtime_seconds=seconds,
                          peak_vram_mb=peak, license=self.license, notes=self.notes)
