"""Frozen image features for G12: dense patch tokens and mask-pooled object features.

CPU works everywhere; GPU is optional.  No weights are downloaded by the stub
backbone used in tests.  DINOv2 weights are fetched by ``transformers`` only
when ``DinoV2Backbone`` is actually used, with a pinned 40-character revision
and ``trust_remote_code=False``.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

DINOV2_SMALL_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
DINOV2_BASE_REVISION = DINOV2_SMALL_REVISION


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


class Backbone:
    name: str = "backbone"
    revision: str = ""
    patch_size: int = 16

    def encode(self, images: Sequence[np.ndarray]) -> Tuple[np.ndarray, int, int]:
        raise NotImplementedError


class StubBackbone(Backbone):
    def __init__(self, patch_size: int = 16, dim: int = 64, seed: int = 0):
        self.patch_size = int(patch_size)
        self.dim = int(dim)
        self.seed = int(seed)
        self.name = "stub"
        self.revision = "stub-0000000000000000000000000000000000000000"

    def encode(self, images: Sequence[np.ndarray]) -> Tuple[np.ndarray, int, int]:
        if not images:
            raise ValueError("at least one image is required")
        H, W = images[0].shape[:2]
        for im in images:
            if im.shape[:2] != (H, W):
                raise ValueError("all images in a batch must have the same size")
        ph = H // self.patch_size
        pw = W // self.patch_size
        n_patches = ph * pw
        rng = np.random.default_rng(self.seed)
        proj = rng.normal(0.0, 1.0 / np.sqrt(3 * self.patch_size * self.patch_size),
                          size=(3 * self.patch_size * self.patch_size, self.dim)).astype(np.float32)
        out = np.zeros((len(images), n_patches, self.dim), dtype=np.float32)
        for bi, im in enumerate(images):
            for py in range(ph):
                for px in range(pw):
                    patch = im[py * self.patch_size:(py + 1) * self.patch_size,
                               px * self.patch_size:(px + 1) * self.patch_size]
                    flat = patch.reshape(-1).astype(np.float32)
                    if flat.size != proj.shape[0]:
                        flat = np.resize(flat, proj.shape[0]).astype(np.float32)
                    out[bi, py * pw + px] = flat @ proj
        return out, ph, pw


class DinoV2Backbone(Backbone):
    def __init__(self, model_name: str = "facebook/dinov2-small", revision: str = DINOV2_SMALL_REVISION,
                 device: str = "cpu", batch_size: int = 8):
        self.model_name = str(model_name)
        self.revision = str(revision)
        self.device = str(device)
        self.batch_size = int(batch_size)
        self.name = "dinov2"
        self._model = None
        self._processor = None
        # patch size for dinov2
        self.patch_size = 14

    def _load(self):
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoImageProcessor, Dinov2Model
        except Exception as e:
            raise ImportError("transformers is required for DinoV2Backbone") from e
        self._processor = AutoImageProcessor.from_pretrained(
            self.model_name, revision=self.revision, trust_remote_code=False)
        self._model = Dinov2Model.from_pretrained(
            self.model_name, revision=self.revision, trust_remote_code=False)
        self._model.eval()
        self._torch = torch

    def encode(self, images: Sequence[np.ndarray]) -> Tuple[np.ndarray, int, int]:
        self._load()
        torch = self._torch
        from PIL import Image as _PILImage
        pil_images = [_PILImage.fromarray(im.astype(np.uint8)) for im in images]
        inputs = self._processor(images=pil_images, return_tensors="pt")
        with torch.no_grad():
            outputs = self._model(**inputs)
        last = outputs.last_hidden_state  # (B, 1+registers+P, D)
        # dinov2-small has no registers? handle generically: patch tokens count should equal grid product
        # compute grid from image size
        H, W = images[0].shape[:2]
        ph = H // self.patch_size
        pw = W // self.patch_size
        n_patches = ph * pw
        # take last n_patches tokens
        patch_tokens = last[:, -n_patches:, :].detach().cpu().numpy().astype(np.float32)
        return patch_tokens, ph, pw


def image_hash(image: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()


def _downsample_mask(mask: np.ndarray, grid_h: int, grid_w: int, patch_size: int) -> np.ndarray:
    H, W = mask.shape[:2]
    out = np.zeros((grid_h, grid_w), dtype=np.float32)
    m = mask.astype(np.float32)
    for py in range(grid_h):
        for px in range(grid_w):
            region = m[py * patch_size:(py + 1) * patch_size,
                       px * patch_size:(px + 1) * patch_size]
            out[py, px] = float(region.mean()) if region.size else 0.0
    return out


def pool_mask_features(patch_tokens: np.ndarray, grid_h: int, grid_w: int,
                       mask: np.ndarray, patch_size: int,
                       min_coverage: float = 0.05) -> Tuple[np.ndarray, float, bool]:
    """Return (vector, coverage, low_coverage) for one object mask."""
    weights = _downsample_mask(mask, grid_h, grid_w, patch_size)  # (gh,gw)
    w = weights.reshape(-1)
    toks = patch_tokens.reshape(grid_h * grid_w, -1)
    denom = float(w.sum())
    if denom <= 1e-8:
        vec = np.zeros(toks.shape[1], dtype=np.float32)
        cov = 0.0
    else:
        vec = (w[:, None] * toks).sum(axis=0) / denom
        cov = float(denom / (grid_h * grid_w))
    low = bool(cov < float(min_coverage))
    return vec.astype(np.float32), cov, low


def box_features_from_mask(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(mask.astype(bool))
    H, W = mask.shape[:2]
    if len(xs) == 0:
        return np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0], dtype=np.float32)
    x1, x2 = xs.min() / W, xs.max() / W
    y1, y2 = ys.min() / H, ys.max() / H
    cx = xs.mean() / W
    cy = ys.mean() / H
    area = len(xs) / (H * W)
    return np.array([x1, y1, x2, y2, cx, cy, area], dtype=np.float32)


def extract_image_features(backbone: Backbone, image: np.ndarray,
                          object_masks: Sequence[np.ndarray],
                          *, min_coverage: float = 0.05,
                          resolution: Optional[Tuple[int, int]] = None) -> ImageFeatureResult:
    if resolution is None:
        resolution = (int(image.shape[0]), int(image.shape[1]))
    toks, gh, gw = backbone.encode([image])
    patch_tokens = toks[0]
    objs = []
    for m in object_masks:
        vec, cov, low = pool_mask_features(patch_tokens, gh, gw, m, backbone.patch_size, min_coverage)
        box = box_features_from_mask(m)
        objs.append(ObjectFeatures(vector=vec, box=box, coverage=cov, low_coverage=low))
    return ImageFeatureResult(patch_tokens=patch_tokens, grid=(gh, gw), objects=objs,
                              backbone=backbone.name, revision=backbone.revision,
                              resolution=resolution)


def extract_batch(backbone: Backbone, images: Sequence[np.ndarray],
                  object_masks_per_image: Sequence[Sequence[np.ndarray]],
                  *, min_coverage: float = 0.05) -> List[ImageFeatureResult]:
    if len(images) != len(object_masks_per_image):
        raise ValueError("images and masks must have the same length")
    toks, gh, gw = backbone.encode(list(images))
    out = []
    for bi, image in enumerate(images):
        objs = []
        for m in object_masks_per_image[bi]:
            vec, cov, low = pool_mask_features(toks[bi], gh, gw, m, backbone.patch_size, min_coverage)
            box = box_features_from_mask(m)
            objs.append(ObjectFeatures(vector=vec, box=box, coverage=cov, low_coverage=low))
        out.append(ImageFeatureResult(patch_tokens=toks[bi], grid=(gh, gw), objects=objs,
                                     backbone=backbone.name, revision=backbone.revision,
                                     resolution=(int(image.shape[0]), int(image.shape[1]))))
    return out


class FeatureCache:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def key(self, image: np.ndarray, backbone_name: str, revision: str, resolution: Tuple[int, int]) -> str:
        h = hashlib.sha256()
        h.update(image_hash(image).encode())
        h.update(backbone_name.encode())
        h.update(revision.encode())
        h.update("x".join(map(str, resolution)).encode())
        return h.hexdigest()

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        p = self.root / (key + ".npz")
        if not p.is_file():
            return None
        try:
            z = np.load(p, allow_pickle=True)
            return {k: z[k] for k in z.files}
        except Exception:
            return None

    def set(self, key: str, data: Dict[str, np.ndarray]) -> None:
        p = self.root / (key + ".npz")
        np.savez(p, **data)

    def put_result(self, key: str, result: ImageFeatureResult) -> None:
        data = {
            "patch_tokens": result.patch_tokens,
            "grid": np.array(result.grid),
            "n_objects": np.array(len(result.objects)),
        }
        for i, o in enumerate(result.objects):
            data[f"obj_{i}_vector"] = o.vector
            data[f"obj_{i}_box"] = o.box
            data[f"obj_{i}_coverage"] = np.array(o.coverage)
            data[f"obj_{i}_low"] = np.array(o.low_coverage)
        self.set(key, data)

    def get_result(self, backbone_name: str, revision: str, resolution: Tuple[int, int],
                   key: str, n_objects: int) -> Optional[ImageFeatureResult]:
        d = self.get(key)
        if d is None:
            return None
        try:
            objs = []
            for i in range(n_objects):
                objs.append(ObjectFeatures(
                    vector=d[f"obj_{i}_vector"],
                    box=d[f"obj_{i}_box"],
                    coverage=float(d[f"obj_{i}_coverage"]),
                    low_coverage=bool(d[f"obj_{i}_low"]),
                ))
            return ImageFeatureResult(
                patch_tokens=d["patch_tokens"],
                grid=tuple(int(x) for x in d["grid"]),
                objects=objs,
                backbone=backbone_name,
                revision=revision,
                resolution=resolution,
            )
        except Exception:
            return None
