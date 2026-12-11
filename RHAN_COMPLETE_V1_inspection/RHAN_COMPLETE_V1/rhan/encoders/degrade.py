"""Pre-registered view degradation (D-036): a controlled way to make single views hard, so that integrating, selecting and abstaining over views has
something to improve on.  Applied to EVERY image of every partition (train, dev, calib, test, held-out categories) at feature-extraction time, with
parameters drawn from the image's own file hash: the same image is always degraded the same way, whatever the extraction order, shard layout or GPU count.

Kinds (one is chosen per degraded image, uniformly from ``kinds``):
  occlusion   one grey rectangle covering a fraction of the image drawn from ``occlusion_area`` (aspect ratio in [0.5, 2], position uniform)
  blur        Gaussian blur, sigma = ``blur_sigma`` x U(0.5, 1.5) pixels at the encoder's input size
  lowres      downsample by ``lowres_factor`` (box filter) and upsample back (bicubic)
Each image is degraded with probability ``p_apply``.  This is a synthetic benchmark property, not a claim about natural image quality; the ground-truth
labels and masks are those of the original image."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Tuple

import numpy as np

KINDS = ("occlusion", "blur", "lowres")
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)


@dataclass(frozen=True)
class DegradationSpec:
    kinds: Tuple[str, ...] = ()
    p_apply: float = 1.0
    occlusion_area: Tuple[float, float] = (0.3, 0.6)
    blur_sigma: float = 2.5
    lowres_factor: int = 4
    seed: int = 0

    @property
    def active(self) -> bool:
        return bool(self.kinds) and self.p_apply > 0

    def validate(self) -> None:
        bad = [k for k in self.kinds if k not in KINDS]
        if bad:
            raise ValueError(f"unknown degradation kinds {bad}; choose from {KINDS}")
        if not (0.0 <= self.p_apply <= 1.0):
            raise ValueError("p_apply must be in [0, 1]")
        lo, hi = self.occlusion_area
        if not (0.0 < lo <= hi < 1.0):
            raise ValueError("occlusion_area must satisfy 0 < lo <= hi < 1")
        if self.blur_sigma <= 0 or self.lowres_factor < 2:
            raise ValueError("blur_sigma must be > 0 and lowres_factor >= 2")

    def identity(self) -> str:
        if not self.active:
            return ""
        s = f"{'+'.join(sorted(self.kinds))}|p={self.p_apply}|occ={self.occlusion_area[0]}-{self.occlusion_area[1]}|blur={self.blur_sigma}|low={self.lowres_factor}|seed={self.seed}"
        return "deg-" + hashlib.sha256(s.encode()).hexdigest()[:10]


def _rng(sha: str, seed: int) -> np.random.Generator:
    return np.random.default_rng([int(sha[:16], 16), int(seed) & 0xFFFFFFFF])


def degrade_chw(x: np.ndarray, sha: str, spec: DegradationSpec) -> np.ndarray:
    """x: CHW float32 in [0, 1] -> same shape.  Deterministic in (sha, spec)."""
    if not spec.active:
        return x
    rng = _rng(sha, spec.seed)
    if rng.random() >= spec.p_apply:
        return x
    kind = spec.kinds[int(rng.integers(len(spec.kinds)))]
    c, h, w = x.shape
    out = x.copy()
    if kind == "occlusion":
        area = float(rng.uniform(*spec.occlusion_area)) * h * w
        ar = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        bh = int(round(min(h, (area * ar) ** 0.5)))
        bw = int(round(min(w, area / max(bh, 1))))
        y0 = int(rng.integers(0, h - bh + 1))
        x0 = int(rng.integers(0, w - bw + 1))
        out[:, y0:y0 + bh, x0:x0 + bw] = _MEAN
        return out
    from PIL import Image, ImageFilter
    im = Image.fromarray(np.clip(np.transpose(out, (1, 2, 0)) * 255.0 + 0.5, 0, 255).astype(np.uint8))
    if kind == "blur":
        im = im.filter(ImageFilter.GaussianBlur(radius=float(spec.blur_sigma * rng.uniform(0.5, 1.5))))
    else:
        f = spec.lowres_factor
        im = im.resize((max(1, w // f), max(1, h // f)), Image.BOX).resize((w, h), Image.BICUBIC)
    return np.transpose(np.asarray(im, dtype=np.float32) / 255.0, (2, 0, 1))
