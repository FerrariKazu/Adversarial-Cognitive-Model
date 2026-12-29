"""Frozen image features for the G12 toy image path (WP12b, off by default).

Two backbones feed mask pooling:

* ``FrozenDinoV2Backbone`` reuses the project's frozen timm DINOv2 ViT-B/14
  adapter (``rhan.encoders.adapters``) at its pinned 40-character hub revision.
  The encoder is never trained, ``trust_remote_code`` is not used anywhere, and
  weights come only from a local file or the pinned revision.  Loading is lazy:
  constructing the backbone downloads and opens nothing.
* ``StubBackbone`` is a deterministic fixed-projection stand-in for CPU tests
  and sanity checks.  It is NOT a visual model and no number from it is
  evidence about any real representation.

Mask pooling weights patch tokens by the fraction of each patch covered by an
object mask.  ``coverage`` is the effective number of fully covered patches
(sum of patch overlap fractions); masks below ``min_coverage`` (default 0.5)
are flagged ``low_coverage``.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.errors import ConfigError, IntegrityError

# Single source of truth for the pinned DINOv2 revision (40 hex characters).
from ..encoders.adapters import DINOV2_B14_REVISION

DEFAULT_MIN_COVERAGE = 0.5


@dataclass
class ObjectFeatures:
    vector: np.ndarray
    box: np.ndarray
    coverage: float
    low_coverage: bool


@dataclass
class ImageFeatureResult:
    patch_tokens: np.ndarray
    grid: Tuple[int, int]
    objects: List[ObjectFeatures]
    backbone: str
    revision: str
    resolution: Tuple[int, int]
    weights_sha256: str = ""


class Backbone:
    name: str = "backbone"
    revision: str = ""
    patch_size: int = 16
    dim: Optional[int] = None
    loaded_weights_sha256: str = ""

    def encode(self, images: Sequence[np.ndarray]) -> Tuple[np.ndarray, int, int]:
        raise NotImplementedError


class StubBackbone(Backbone):
    """Deterministic fixed linear projection of raw patches. NOT a visual model."""

    def __init__(self, patch_size: int = 16, dim: int = 64, seed: int = 0):
        self.patch_size = int(patch_size)
        self.dim = int(dim)
        self.seed = int(seed)
        self.name = "stub"
        self.revision = "stub-0000000000000000000000000000000000000000"
        self.loaded_weights_sha256 = ""
        if self.patch_size < 1 or self.dim < 1:
            raise ValueError("patch_size and dim must be positive")
        rng = np.random.default_rng(self.seed)
        self._proj = rng.normal(0.0, 1.0 / np.sqrt(3.0 * self.patch_size * self.patch_size),
                                size=(3 * self.patch_size * self.patch_size, self.dim)).astype(np.float32)

    def encode(self, images: Sequence[np.ndarray]) -> Tuple[np.ndarray, int, int]:
        if not images:
            raise ValueError("at least one image is required")
        h, w = images[0].shape[:2]
        if h < self.patch_size or w < self.patch_size:
            raise ValueError("image is smaller than one patch")
        if h % self.patch_size or w % self.patch_size:
            raise ValueError(f"image size {(h, w)} is not divisible by patch size {self.patch_size}")
        for im in images:
            if im.shape[:2] != (h, w):
                raise ValueError("all images in a batch must have the same size")
        ph, pw = h // self.patch_size, w // self.patch_size
        ps = self.patch_size
        out = np.zeros((len(images), ph * pw, self.dim), dtype=np.float32)
        for bi, im in enumerate(images):
            arr = np.asarray(im, dtype=np.float32)
            if arr.ndim == 2:
                arr = np.repeat(arr[:, :, None], 3, axis=2)
            if arr.shape[2] != 3:
                raise ValueError("expected RGB images with 3 channels")
            arr = arr / 255.0
            patches = arr.reshape(ph, ps, pw, ps, 3).transpose(0, 2, 1, 3, 4).reshape(ph * pw, -1)
            out[bi] = patches @ self._proj
        return out, ph, pw


class FrozenDinoV2Backbone(Backbone):
    """Frozen DINOv2 ViT-B/14 through the project encoder adapter (pinned revision)."""

    def __init__(self, *, image_size: int = 224, weights_file: str = "", weights_sha256: str = "",
                 device: str = "cpu", batch_size: int = 8, revision: str = DINOV2_B14_REVISION):
        if not isinstance(revision, str) or len(revision) != 40 or \
                any(ch not in "0123456789abcdef" for ch in revision):
            raise ConfigError("DINOv2 revision must be a pinned 40-character lowercase hex string")
        if revision != DINOV2_B14_REVISION:
            raise ConfigError(f"DINOv2 must use the pinned revision {DINOV2_B14_REVISION}; got {revision!r}")
        self.revision = revision
        self.name = "dinov2-b14"
        self.patch_size = 14
        self.image_size = int(image_size)
        if self.image_size < self.patch_size or self.image_size % self.patch_size:
            raise ConfigError(f"image_size must be a positive multiple of {self.patch_size}; got {image_size!r}")
        self.weights_file = str(weights_file)
        self.weights_sha256 = str(weights_sha256)
        if self.weights_sha256 and (len(self.weights_sha256) != 64 or
                                    any(ch not in "0123456789abcdef" for ch in self.weights_sha256)):
            raise ConfigError("weights_sha256 must be a 64-character lowercase hex digest")
        self.device = str(device)
        self.batch_size = max(1, int(batch_size))
        self.dim: Optional[int] = None
        self.loaded_weights_sha256: str = ""
        self.encoder_id: str = ""
        self._adapter = None

    def _load(self) -> None:
        if self._adapter is not None:
            return
        if not self.weights_file:
            raise ConfigError("FrozenDinoV2Backbone needs an explicit local .safetensors checkpoint; hub download is disabled")
        if Path(self.weights_file).suffix.lower() != ".safetensors":
            raise ConfigError("FrozenDinoV2Backbone accepts only local .safetensors checkpoints")
        from ..encoders import adapters as _enc_adapters

        cfg = _enc_adapters.EncoderConfig(
            name=_enc_adapters.DINOV2_B14_TIMM,
            hf_repo=_enc_adapters.DINOV2_B14_REPO,
            revision=self.revision,
            weights_file=self.weights_file,
            weights_sha256=self.weights_sha256,
            image_size=self.image_size,
            patch_size=self.patch_size,
            preprocess="resize_squash",
        )
        adapter = _enc_adapters.build_encoder("dinov2-b14", cfg)
        if hasattr(adapter, "cfg") and getattr(adapter.cfg, "revision", self.revision) != self.revision:
            raise ConfigError("DINOv2 adapter revision does not match the pinned revision")
        model = getattr(adapter, "model", None)
        if model is not None:
            if bool(model.training) or any(p.requires_grad for p in model.parameters()):
                raise ConfigError("DINOv2 adapter must be in eval mode with all parameters frozen")
        actual = str(getattr(adapter, "weights_sha256", ""))
        if self.weights_sha256 and actual and actual != self.weights_sha256:
            raise IntegrityError("DINOv2 adapter loaded a checkpoint with an unexpected SHA-256")
        if self.device != "cpu":
            adapter.to(self.device)
        self._adapter = adapter
        self.dim = int(adapter.dim)
        self.loaded_weights_sha256 = actual
        self.encoder_id = str(getattr(adapter, "encoder_id", ""))

    def frozen_report(self) -> Dict[str, Any]:
        """Return proof fields that the loaded encoder is frozen; requires a loaded adapter with a model."""
        if self._adapter is None:
            self._load()
        model = getattr(self._adapter, "model", None)
        if model is None:
            raise ConfigError("DINOv2 adapter does not expose a model; cannot verify frozen inference")
        params = list(model.parameters())
        return {
            "adapter": self.encoder_id,
            "revision": self.revision,
            "weights_sha256": self.loaded_weights_sha256,
            "dim": self.dim,
            "n_params": int(sum(p.numel() for p in params)),
            "n_trainable_params": int(sum(p.numel() for p in params if p.requires_grad)),
            "model_training": bool(model.training),
            "all_requires_grad_false": bool(all(not p.requires_grad for p in params)),
            "device": str(next(model.parameters()).device) if params else self.device,
        }

    def encode(self, images: Sequence[np.ndarray]) -> Tuple[np.ndarray, int, int]:
        if not images:
            raise ValueError("at least one image is required")
        self._load()
        import torch
        from PIL import Image as _PILImage
        from ..encoders.preprocess import normalise, preprocess_image

        arrays = []
        for im in images:
            arr = np.asarray(im)
            if arr.ndim == 2:
                arr = np.repeat(arr[:, :, None], 3, axis=2)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError("expected RGB images with 3 channels")
            pil = _PILImage.fromarray(arr.astype(np.uint8), mode="RGB")
            arrays.append(preprocess_image(pil, size=self.image_size, mode="resize_squash"))
        grid = self.image_size // self.patch_size
        n_patches = grid * grid
        chunks = []
        with torch.no_grad():
            for start in range(0, len(arrays), self.batch_size):
                batch = torch.from_numpy(np.stack(arrays[start:start + self.batch_size]).astype(np.float32))
                batch = normalise(batch).to(self.device)
                _cls, patches, _inter = self._adapter.tokens(batch)
                if int(patches.shape[0]) != batch.shape[0] or int(patches.shape[1]) != n_patches:
                    raise RuntimeError(f"unexpected patch token shape from DINOv2 adapter: {tuple(patches.shape)}")
                chunks.append(patches.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0), grid, grid


def image_hash(image: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()


def _axis_overlap(n: int, g: int) -> np.ndarray:
    """(g, n) overlap lengths between g equal cells and n unit pixels (exact area fractions)."""
    weights = np.zeros((g, n), dtype=np.float64)
    edges = np.linspace(0.0, float(n), g + 1)
    for j in range(g):
        a, b = float(edges[j]), float(edges[j + 1])
        for i in range(max(0, int(np.floor(a))), min(n, int(np.ceil(b)))):
            overlap = min(b, float(i + 1)) - max(a, float(i))
            if overlap > 0:
                weights[j, i] = overlap
    return weights


def _mask_patch_fractions(mask: np.ndarray, grid_h: int, grid_w: int) -> np.ndarray:
    """Mean mask value in each patch cell, independent of the model input resolution.

    The model crops/resizes (squashes) the original mask image into its square input, so
    patch py spans mask rows ``[py*h/grid_h, (py+1)*h/grid_h]``.  This exact area map fixes
    the previous mismatch where a 96x96 mask was sampled with 14-pixel DINOv2 patch steps.
    """
    m = np.asarray(mask, dtype=np.float64)
    h, w = m.shape[:2]
    if h < 1 or w < 1:
        raise ValueError("mask must be non-empty")
    wy, wx = _axis_overlap(h, grid_h), _axis_overlap(w, grid_w)
    cell_area = (float(h) / grid_h) * (float(w) / grid_w)
    return (wy @ m @ wx.T) / cell_area


def pool_mask_features(patch_tokens: np.ndarray, grid_h: int, grid_w: int,
                       mask: np.ndarray, patch_size: int,
                       min_coverage: float = DEFAULT_MIN_COVERAGE) -> Tuple[np.ndarray, float, bool]:
    """Return ``(vector, coverage, low_coverage)`` for one object mask.

    ``coverage`` is the effective number of fully covered patches (sum of
    per-patch mask fractions).  ``low_coverage`` is true when it is below
    ``min_coverage``.
    """
    if patch_tokens.shape[0] != grid_h * grid_w:
        raise ValueError("patch token count does not match the grid")
    if patch_size < 1:
        raise ValueError("patch_size must be positive")
    weights = _mask_patch_fractions(mask, grid_h, grid_w).reshape(-1)
    toks = patch_tokens.reshape(grid_h * grid_w, -1)
    denom = float(weights.sum())
    coverage = denom
    if denom <= 1e-8:
        vec = np.zeros(toks.shape[1], dtype=np.float32)
    else:
        vec = (weights[:, None] * toks).sum(axis=0) / denom
    return vec.astype(np.float32), coverage, bool(coverage < float(min_coverage))


def box_features_from_mask(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(np.asarray(mask, dtype=bool))
    h, w = mask.shape[:2]
    if len(xs) == 0:
        return np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0], dtype=np.float32)
    return np.array([xs.min() / w, ys.min() / h, xs.max() / w, ys.max() / h,
                     xs.mean() / w, ys.mean() / h, len(xs) / (h * w)], dtype=np.float32)


def _check_mask_shape(mask: np.ndarray, image_shape: Tuple[int, ...]) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.shape[:2] != tuple(image_shape[:2]):
        raise ValueError(f"mask shape {arr.shape[:2]} does not match image size {tuple(image_shape[:2])}")
    return arr.astype(bool)


def extract_image_features(backbone: Backbone, image: np.ndarray,
                           object_masks: Sequence[np.ndarray],
                           *, min_coverage: float = DEFAULT_MIN_COVERAGE) -> ImageFeatureResult:
    masks = [_check_mask_shape(m, image.shape) for m in object_masks]
    tokens, grid_h, grid_w = backbone.encode([image])
    if tokens.shape[0] != 1:
        raise RuntimeError("backbone returned an unexpected batch size")
    patch_tokens = tokens[0]
    objects = []
    for mask in masks:
        vec, cov, low = pool_mask_features(patch_tokens, grid_h, grid_w, mask,
                                           backbone.patch_size, min_coverage)
        objects.append(ObjectFeatures(vector=vec, box=box_features_from_mask(mask),
                                      coverage=cov, low_coverage=low))
    return ImageFeatureResult(patch_tokens=patch_tokens, grid=(grid_h, grid_w), objects=objects,
                              backbone=backbone.name, revision=backbone.revision,
                              resolution=(int(image.shape[0]), int(image.shape[1])),
                              weights_sha256=str(getattr(backbone, "loaded_weights_sha256", "")))


def extract_batch(backbone: Backbone, images: Sequence[np.ndarray],
                  object_masks_per_image: Sequence[Sequence[np.ndarray]],
                  *, min_coverage: float = DEFAULT_MIN_COVERAGE) -> List[ImageFeatureResult]:
    if len(images) != len(object_masks_per_image):
        raise ValueError("images and masks must have the same length")
    checked = [[_check_mask_shape(m, im.shape) for m in masks]
               for im, masks in zip(images, object_masks_per_image)]
    tokens, grid_h, grid_w = backbone.encode(list(images))
    out = []
    for bi, image in enumerate(images):
        objects = []
        for mask in checked[bi]:
            vec, cov, low = pool_mask_features(tokens[bi], grid_h, grid_w, mask,
                                               backbone.patch_size, min_coverage)
            objects.append(ObjectFeatures(vector=vec, box=box_features_from_mask(mask),
                                          coverage=cov, low_coverage=low))
        out.append(ImageFeatureResult(patch_tokens=tokens[bi], grid=(grid_h, grid_w), objects=objects,
                                      backbone=backbone.name, revision=backbone.revision,
                                      resolution=(int(image.shape[0]), int(image.shape[1])),
                                      weights_sha256=str(getattr(backbone, "loaded_weights_sha256", ""))))
    return out


class FeatureCache:
    """Small hash-keyed cache; the key includes the image, masks, backbone identity and coverage threshold."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate_key(key: str) -> str:
        if not isinstance(key, str) or not key or any(ch in key for ch in ("/", "\\", "\x00")):
            raise ValueError(f"invalid cache key {key!r}")
        return key

    def key(self, image: np.ndarray, backbone_name: str, revision: str,
            resolution: Tuple[int, int], masks: Optional[Sequence[np.ndarray]] = None,
            min_coverage: float = DEFAULT_MIN_COVERAGE, weights_sha256: str = "") -> str:
        h = hashlib.sha256()
        h.update(image_hash(image).encode("utf-8"))
        h.update(b"\x00" + str(backbone_name).encode("utf-8"))
        h.update(b"\x00" + str(revision).encode("utf-8"))
        h.update(b"\x00" + str(weights_sha256).encode("utf-8"))
        h.update(b"\x00" + "x".join(map(str, resolution)).encode("utf-8"))
        h.update(b"\x00" + repr(float(min_coverage)).encode("utf-8"))
        if masks is not None:
            for mask in masks:
                arr = np.ascontiguousarray(np.asarray(mask, dtype=bool))
                h.update(b"\x00" + str(arr.shape).encode("utf-8") + arr.tobytes())
        return h.hexdigest()

    def _path(self, key: str) -> Path:
        return self.root / (self._validate_key(key) + ".npz")

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        p = self._path(key)
        if not p.is_file():
            return None
        try:
            with np.load(p, allow_pickle=False) as z:
                return {k: z[k] for k in z.files}
        except Exception:
            return None

    def set(self, key: str, data: Dict[str, np.ndarray]) -> None:
        np.savez(self._path(key), **data)

    def put_result(self, key: str, result: ImageFeatureResult) -> None:
        data: Dict[str, Any] = {
            "patch_tokens": result.patch_tokens,
            "grid": np.asarray(result.grid, dtype=np.int64),
            "resolution": np.asarray(result.resolution, dtype=np.int64),
            "backbone": np.asarray(result.backbone),
            "revision": np.asarray(result.revision),
            "weights_sha256": np.asarray(result.weights_sha256),
            "n_objects": np.asarray(len(result.objects), dtype=np.int64),
        }
        for i, o in enumerate(result.objects):
            data[f"obj_{i}_vector"] = o.vector
            data[f"obj_{i}_box"] = o.box
            data[f"obj_{i}_coverage"] = np.asarray(float(o.coverage), dtype=np.float64)
            data[f"obj_{i}_low"] = np.asarray(bool(o.low_coverage), dtype=bool)
        self.set(key, data)

    def get_result(self, key: str) -> Optional[ImageFeatureResult]:
        d = self.get(key)
        if d is None:
            return None
        try:
            n = int(d["n_objects"])
            objects = [ObjectFeatures(vector=d[f"obj_{i}_vector"], box=d[f"obj_{i}_box"],
                                      coverage=float(d[f"obj_{i}_coverage"]),
                                      low_coverage=bool(d[f"obj_{i}_low"])) for i in range(n)]
            return ImageFeatureResult(patch_tokens=d["patch_tokens"],
                                      grid=tuple(int(x) for x in d["grid"]),
                                      objects=objects,
                                      backbone=str(d["backbone"]),
                                      revision=str(d["revision"]),
                                      resolution=tuple(int(x) for x in d["resolution"]),
                                      weights_sha256=str(d["weights_sha256"]) if "weights_sha256" in d else "")
        except Exception:
            return None
