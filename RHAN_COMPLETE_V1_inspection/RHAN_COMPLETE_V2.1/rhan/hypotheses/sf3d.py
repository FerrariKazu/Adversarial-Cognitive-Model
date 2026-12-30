"""Stable Fast 3D runner.

Code and gated weights live outside the repo under ``~/rhan_models/stable_fast_3d/`` (``code/``,
``weights/``, ``venv/``). Run it from that venv. Nothing is vendored or redistributed, and the
output is a PREDICTED hypothesis, never evidence.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .generator import (BaseBackend, Geometry, Hypothesis, ModelUnavailable, MODEL_ROOT, crop_foreground,
                        sample_surface)

SF3D_CODE_REVISION = "ff21fc491b4dc5314bf6734c7c0dabd86b5f5bb2"
SF3D_WEIGHTS_REVISION = "f0c9a8ffd62cb1bbc8a7a53c9f87a0be1b6be778"
# The model also pulls these two; both are loaded from local files at a fixed revision.
DINOV2_REVISION = "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
CLIP_REVISION = "1a25a446712ba5ee05982a381eed697ef9b435cf"   # laion/CLIP-ViT-B-32-laion2B-s34B-b79K


def to_rgba(image: Any, mask: Any) -> Any:
    """Cropped, centred RGBA input. Without a mask the image must carry its own alpha."""
    from PIL import Image
    src = Image.open(image) if isinstance(image, (str, Path)) else image
    if not isinstance(src, Image.Image):
        src = Image.fromarray(np.asarray(src).astype(np.uint8))
    if mask is None:
        if "A" not in src.getbands() or np.array(src.getchannel("A")).min() > 127:
            raise ValueError("stable_fast_3d needs an object mask or an image with a transparent background")
        mask = np.array(src.getchannel("A")) > 127
    m = np.asarray(mask)
    m = (m[:, :, 0] if m.ndim == 3 else m).astype(bool)
    rgb = crop_foreground(np.array(src.convert("RGB")), m)
    alpha = crop_foreground(np.full(m.shape + (3,), 255, np.uint8), m)[:, :, 0]
    return Image.fromarray(np.dstack([rgb, np.where(alpha == 255, 255, 0).astype(np.uint8)]), "RGBA")


def read_safetensors_with_safetensors() -> None:
    """The pinned open_clip passes .safetensors files to torch.load; read them properly instead."""
    import open_clip.factory as factory
    original = factory.load_state_dict
    if getattr(original, "_rhan_safetensors", False):
        return

    def load(path: str, map_location: str = "cpu"):
        if str(path).endswith(".safetensors"):
            from safetensors.torch import load_file
            return load_file(path, device=map_location)
        return original(path, map_location)

    load._rhan_safetensors = True
    factory.load_state_dict = load


class StableFast3DBackend(BaseBackend):
    backend = "stable_fast_3d"
    license = "Stability licence, gated (owner must accept terms)"
    notes = f"Code {SF3D_CODE_REVISION}, weights stabilityai/stable-fast-3d {SF3D_WEIGHTS_REVISION}."
    code_revision = SF3D_CODE_REVISION
    weights_revision = SF3D_WEIGHTS_REVISION

    def __init__(self, model_root: Optional[str | Path] = None, device: str = "cuda",
                 runner: Optional[Any] = None, texture_resolution: int = 512, max_points: int = 20000,
                 low_vram: bool = False):
        root = Path(model_root) if model_root is not None else (MODEL_ROOT / self.backend)
        super().__init__(model_root=root, device=device, runner=runner)
        self.code_dir = root / "code"
        self.weights_dir = root / "weights"
        self.texture_resolution = int(texture_resolution)
        self.max_points = int(max_points)
        self.low_vram = bool(low_vram)
        self._model = None

    def dependencies(self) -> tuple[Path, Path]:
        """Local DINOv2 snapshot and CLIP weights (``<model_root>/clip``, downloaded at CLIP_REVISION)."""
        hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
        return (hub / "models--facebook--dinov2-large" / "snapshots" / DINOV2_REVISION,
                self.model_root / "clip" / "open_clip_model.safetensors")

    def pinned_config(self) -> str:
        """Write a copy of the model config that names the local files, and return its file name."""
        dino, clip = self.dependencies()
        text = (self.weights_dir / "config.yaml").read_text()
        for old, new in (('"facebook/dinov2-large"', f'"{dino}"'),
                         ("image_estimator:\n", f'image_estimator:\n  pretrain: "{clip}"\n')):
            if text.count(old) != 1:
                raise ModelUnavailable(f"stable_fast_3d: unexpected config, cannot pin {old.strip()}")
            text = text.replace(old, new)
        (self.weights_dir / "config.pinned.yaml").write_text(text)
        return "config.pinned.yaml"

    def revision_ok(self) -> bool:
        try:
            out = subprocess.run(["git", "-C", str(self.code_dir), "rev-parse", "HEAD"],
                                 capture_output=True, text=True, check=False)
        except OSError:
            return False
        return out.returncode == 0 and out.stdout.strip() == self.code_revision

    def is_available(self) -> bool:
        if self.runner is not None:
            return True
        return (self.revision_ok() and (self.weights_dir / "config.yaml").is_file()
                and (self.weights_dir / "model.safetensors").is_file()
                and all(p.exists() for p in self.dependencies()))

    def _load_model(self):
        if self._model is None:
            if str(self.code_dir) not in sys.path:
                sys.path.insert(0, str(self.code_dir))
            from sf3d.system import SF3D  # external checkout, never vendored
            read_safetensors_with_safetensors()
            model = SF3D.from_pretrained(str(self.weights_dir), config_name=self.pinned_config(),
                                         weight_name="model.safetensors")
            if self.low_vram:                    # halve the two largest parts before they reach the GPU
                import torch
                for part in ("image_tokenizer", "backbone"):
                    getattr(model, part).to(torch.bfloat16)
            self._model = model.to(self.device).eval()
        return self._model

    def generate(self, image: Any, mask: Any) -> Hypothesis:
        if self.runner is not None:
            return super().generate(image, mask)
        if not self.is_available():
            raise ModelUnavailable(f"stable_fast_3d: need pinned checkout {self.code_revision} at "
                                   f"{self.code_dir} weights at {self.weights_dir} "
                                   f"and {[str(p) for p in self.dependencies()]}")
        rgba = to_rgba(image, mask)
        import torch
        model = self._load_model()
        cuda = self.device.startswith("cuda")
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.no_grad(), (torch.autocast("cuda", dtype=torch.bfloat16) if cuda else nullcontext()):
            mesh, _ = model.run_image(rgba, bake_resolution=self.texture_resolution)
        if cuda:
            torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        peak = float(torch.cuda.max_memory_allocated() / (1024 * 1024)) if cuda else None
        verts, faces = np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces, dtype=int)
        try:                                      # the model bakes a texture; read it back per vertex
            colors = np.asarray(mesh.visual.to_color().vertex_colors)[:, :3]
        except Exception:
            colors = None
        geometry = Geometry(format="mesh", points=sample_surface(verts, faces, self.max_points),
                            vertices=verts, faces=faces, colors=colors,
                            metadata={"backend": self.backend, "code_revision": self.code_revision,
                                      "weights_revision": self.weights_revision, "peak_vram_mb": peak})
        return Hypothesis(geometry=geometry, backend=self.backend, runtime_seconds=seconds,
                          peak_vram_mb=peak, license=self.license, notes=self.notes)
