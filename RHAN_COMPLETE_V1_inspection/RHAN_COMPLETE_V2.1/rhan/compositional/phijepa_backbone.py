"""Frozen Phi-JEPA ViT-B/16 for the G12 toy image path (optional, off by default).

The code and weights are NOT part of this library. They are under the PhiJEPA Non-commercial
License (OIST): research use only. The owner keeps a checkout and the weights under
``~/rhan_models/phijepa``; nothing of theirs is copied into this repository.

At the native 224 px input this encoder gives 14 x 14 = 196 patch tokens, while DINOv2 ViT-B/14
gives 16 x 16 = 256. Report that difference with any comparison between the two.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np

from ..core.errors import ConfigError, IntegrityError
from .image_features import Backbone

PHIJEPA_CODE_REVISION = "78ba3d0288d338a786c97a7ccbe9611ae655ed33"
DEFAULT_CODE_DIR = Path.home() / "rhan_models" / "phijepa" / "code"


class FrozenPhiJepaBackbone(Backbone):
    def __init__(self, *, weights_file: str, weights_sha256: str, image_size: int = 224, device: str = "cpu",
                 batch_size: int = 64, code_dir: str | Path = DEFAULT_CODE_DIR):
        if Path(weights_file).suffix != ".pth" or len(weights_sha256) != 64:
            raise ConfigError("Phi-JEPA needs a local encoder .pth file and its 64-hex sha256")
        if image_size % 16:
            raise ConfigError("image_size must be a multiple of 16")
        self.name, self.revision, self.patch_size, self.dim = "phijepa-b16", PHIJEPA_CODE_REVISION, 16, 768
        self.weights_file, self.weights_sha256 = str(weights_file), str(weights_sha256)
        self.image_size, self.device, self.batch_size = int(image_size), str(device), max(1, int(batch_size))
        self.code_dir = Path(code_dir)
        self.loaded_weights_sha256 = ""
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        head = subprocess.run(["git", "-C", str(self.code_dir), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=False)
        if head.stdout.strip() != PHIJEPA_CODE_REVISION:
            raise ConfigError(f"Phi-JEPA checkout at {self.code_dir} is not at {PHIJEPA_CODE_REVISION}")
        digest = hashlib.sha256(Path(self.weights_file).read_bytes()).hexdigest()
        if digest != self.weights_sha256:
            raise IntegrityError("Phi-JEPA weights do not match the given sha256")
        import torch
        if str(self.code_dir) not in sys.path:
            sys.path.append(str(self.code_dir))
        from phijepa.vit import ARCHS, VisionTransformer          # external checkout, never vendored
        model = VisionTransformer(img_size=224, **ARCHS["vit_base_patch16"])
        state = torch.load(self.weights_file, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"] if "model" in state else state)
        self._model = model.eval().requires_grad_(False).to(self.device)
        self.loaded_weights_sha256 = digest

    def encode(self, images: Sequence[np.ndarray]) -> Tuple[np.ndarray, int, int]:
        if not images:
            raise ValueError("at least one image is required")
        self._load()
        import torch
        from PIL import Image

        from ..encoders.preprocess import normalise, preprocess_image
        arrays = [preprocess_image(Image.fromarray(np.asarray(im).astype(np.uint8), mode="RGB"),
                                   size=self.image_size, mode="resize_squash") for im in images]
        chunks = []
        with torch.no_grad():
            for start in range(0, len(arrays), self.batch_size):
                batch = torch.from_numpy(np.stack(arrays[start:start + self.batch_size]).astype(np.float32))
                chunks.append(self._model.features(normalise(batch).to(self.device)).cpu().numpy())
        grid = self.image_size // self.patch_size
        return np.concatenate(chunks).astype(np.float32), grid, grid
