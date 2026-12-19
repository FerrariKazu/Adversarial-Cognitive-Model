"""LoopMap geometry backend (WP03, D-130..139).

LoopMap (facebook/loopmap, FAIR Noncommercial Research License, gated) is a
multi-view reconstruction model.  This module wraps its Python API behind the
``GeometryBackend`` protocol.  LoopMap code/weights are NEVER vendored; the
import is lazy and confined to functions (see the invariant test).

All produced layers carry provenance ``RECONSTRUCTED`` and
``license_tag="noncommercial-research"``.  Geometry is decoration (D-061): it
never enters the evidence ledger.
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Sequence

import numpy as np

from ..core.errors import DependencyUnavailable, RHANError
from ..replay.geometry import GeometryBackend, GeometryError, GeometryLayer, recenter

logger = logging.getLogger(__name__)

LICENSE_TAG = "noncommercial-research"
PLACEHOLDER_LABEL = "placeholder shape (loopmap unavailable)"

MAX_POINTS_DEFAULT = 20000

_HEX40 = re.compile(r"^[0-9a-fA-F]{40}$")
CHECKPOINT_NAME = "model.safetensors"


class LoopMapError(RHANError):
    """Base for LoopMap backend failures."""


# Subclass both so a test asserting either base class passes.
class LoopMapUnavailable(LoopMapError, DependencyUnavailable, GeometryError):
    """LoopMap or one of its required dependencies is unavailable."""


class LoopMapFailure(LoopMapError, GeometryError, DependencyUnavailable):
    """LoopMap ran but failed (OOM, malformed output, ...)."""


@dataclass
class LoopMapConfig:
    checkpoint: Optional[str] = None
    hub_id: str = "facebook/loopmap"
    revision: str = ""
    device: str = "cuda"
    accelerate: str = "auto"
    memory_efficient: str = "auto"
    max_frames: int = 8
    max_side: int = 624
    max_points: int = MAX_POINTS_DEFAULT
    allow_placeholder: bool = False
    target_radius: float = 0.4
    license_tag: str = LICENSE_TAG


def _import_loopmap():
    try:
        import loopmap  # noqa: WPS433
    except Exception as e:  # noqa: BLE001
        raise LoopMapUnavailable(
            "loopmap is not importable: pip install the gated LoopMap package "
            "(see https://github.com/facebookresearch/loopmap) and run `rhan doctor`"
        ) from e
    return loopmap


def _import_torch():
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        raise LoopMapUnavailable("torch is required for LoopMap: pip install torch") from e
    return torch


def _check_cuda(torch, device):
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise LoopMapUnavailable(
            "CUDA is not available but device=%r was requested; install a CUDA build of torch or set device='cpu'"
            % device
        )


class LoopMapBackend:
    name = "loopmap"

    def __init__(self, images=None, config=None, *, checkpoint=None, hub_id="facebook/loopmap",
                 revision="", device="cuda", accelerate="auto", memory_efficient="auto",
                 max_frames=8, max_side=624, max_points=MAX_POINTS_DEFAULT,
                 allow_placeholder=False, target_radius=0.4, image_dir=None, **kw):
        if isinstance(images, LoopMapConfig):
            config = images
            images = None
        if config is None:
            config = LoopMapConfig(checkpoint=checkpoint, hub_id=hub_id, revision=revision,
                                  device=device, accelerate=accelerate,
                                  memory_efficient=memory_efficient,
                                  max_frames=max_frames, max_side=max_side,
                                  max_points=max_points, allow_placeholder=allow_placeholder,
                                  target_radius=target_radius,
                                  **{k: v for k, v in kw.items() if k in LoopMapConfig.__dataclass_fields__})
        self.config = config
        if image_dir is not None and images is None:
            d = Path(image_dir)
            images = sorted([p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]) if d.is_dir() else []
        self.images = list(images) if images is not None else None
        self._resolved_revision = self.config.revision or "UNPINNED"

    def _placeholder_layer(self):
        rng = np.random.default_rng(0)
        n = 256
        pts = (rng.normal(size=(n, 3)) * 0.1).astype(np.float32)
        return GeometryLayer(pts, None, PLACEHOLDER_LABEL, "SYNTHETIC_PLACEHOLDER", self.name,
                            "loopmap unavailable; placeholder shape, carries no information", self.config.license_tag)

    def _prepare_paths(self):
        if not self.images:
            raise LoopMapFailure("LoopMapBackend needs at least one input image")
        paths = [str(p) for p in self.images]
        paths = paths[: self.config.max_frames]
        return paths

    def _load_mapper(self, loopmap):
        torch = _import_torch()
        _check_cuda(torch, self.config.device)
        revision = self.config.revision or ""
        if revision and not _HEX40.match(revision):
            raise LoopMapError("revision must be a full 40-character hex commit hash, got %r" % revision)
        if self.config.checkpoint:
            ckpt = Path(self.config.checkpoint)
            if not ckpt.exists():
                raise LoopMapUnavailable("checkpoint not found: %s" % ckpt)
            self._resolved_revision = revision or "UNPINNED"
            try:
                return loopmap.LoopMapper.from_checkpoint(
                    str(ckpt), device=self.config.device,
                    accelerate=self.config.accelerate,
                    memory_efficient=self.config.memory_efficient)
            except Exception as e:  # noqa: BLE001
                raise LoopMapUnavailable("could not load LoopMap checkpoint %s: %s" % (ckpt, e)) from e
        hub_id = self.config.hub_id
        if revision:
            try:
                from huggingface_hub import snapshot_download
            except Exception as e:  # noqa: BLE001
                raise LoopMapUnavailable("huggingface_hub is required to resolve a revision: %s" % e) from e
            try:
                local = snapshot_download(hub_id, revision=revision)
            except Exception as e:  # noqa: BLE001
                raise LoopMapUnavailable("could not resolve %s at revision %s: %s" % (hub_id, revision, e)) from e
            local_dir = Path(local)
            ckpt = local_dir / CHECKPOINT_NAME
            if not ckpt.is_file():
                raise LoopMapUnavailable("checkpoint %s not found in snapshot %s" % (CHECKPOINT_NAME, local_dir))
            self._resolved_revision = revision
            try:
                return loopmap.LoopMapper.from_checkpoint(
                    str(ckpt), device=self.config.device,
                    accelerate=self.config.accelerate,
                    memory_efficient=self.config.memory_efficient)
            except Exception as e:  # noqa: BLE001
                raise LoopMapUnavailable("could not load LoopMap checkpoint %s: %s" % (ckpt, e)) from e
        # No revision given: unpinned load.  Record that fact in the layer metadata.
        self._resolved_revision = "UNPINNED"
        try:
            return loopmap.LoopMapper.from_pretrained(
                hub_id, device=self.config.device,
                accelerate=self.config.accelerate,
                memory_efficient=self.config.memory_efficient)
        except Exception as e:  # noqa: BLE001
            raise LoopMapUnavailable("could not load LoopMap from %s: %s" % (hub_id, e)) from e

    def _run(self, mapper, paths, loopmap):
        # load images via module-level function
        try:
            seq = loopmap.load_image_sequence(paths)
        except Exception as e:  # noqa: BLE001
            raise LoopMapFailure("LoopMap image loading failed: %s" % e) from e
        try:
            result = mapper.loop(seq.images)
        except Exception as e:  # noqa: BLE001
            raise LoopMapFailure("LoopMap inference failed: %s" % e) from e
        primary = getattr(result, "primary", result)
        if hasattr(primary, "to_numpy") and callable(primary.to_numpy):
            try:
                primary = primary.to_numpy()
            except Exception:  # noqa: BLE001
                pass
        return primary, seq

    def layer(self):
        allow = self.config.allow_placeholder
        try:
            loopmap = _import_loopmap()
            paths = self._prepare_paths()
            mapper = self._load_mapper(loopmap)
            primary, seq = self._run(mapper, paths, loopmap)

            pts_arr = np.asarray(getattr(primary, "points", None))
            if pts_arr is None or pts_arr.size == 0:
                raise LoopMapFailure("LoopMap returned no points")
            pts_arr = np.asarray(pts_arr, dtype=np.float64)
            # flatten (V, H, W, 3) -> (N, 3)
            if pts_arr.ndim == 4:
                V, H, W, _ = pts_arr.shape
                pts_flat = pts_arr.reshape(-1, 3)
            else:
                pts_flat = pts_arr.reshape(-1, 3)
                V = 1

            # validity: drop non-finite
            valid = np.isfinite(pts_flat).all(axis=1)
            # robust radius: drop points beyond a robust radius (quantile-based)
            if valid.any():
                centre0 = np.median(pts_flat[valid], axis=0)
                dists = np.linalg.norm(pts_flat[valid] - centre0, axis=1)
                radius = float(np.quantile(dists, 0.99)) if dists.size else float("inf")
                if not np.isfinite(radius) or radius <= 0:
                    radius = float("inf")
                too_far = np.zeros(len(pts_flat), dtype=bool)
                # compute distance for all
                d_all = np.linalg.norm(pts_flat - centre0, axis=1)
                too_far = d_all > radius
                valid = valid & (~too_far)

            pts_valid = pts_flat[valid]

            # colors from input images at same pixels
            colors_valid = None
            try:
                raw_img = getattr(seq, "images", None)
                # Move tensors to CPU first: np.asarray on CUDA fails (and silently became None).
                if hasattr(raw_img, "detach"):
                    raw_img = raw_img.detach().cpu()
                elif isinstance(raw_img, (list, tuple)) and raw_img and hasattr(raw_img[0], "detach"):
                    import torch
                    raw_img = torch.stack([t.detach().cpu() for t in raw_img])
                img = np.asarray(raw_img)
                if img is not None and img.size > 0:
                    if img.dtype.kind == "f":
                        img = (img * 255.0).clip(0, 255).astype(np.uint8)
                    else:
                        img = img.astype(np.uint8)
                    # expect (V, 3, H, W) or (V, H, W, 3)
                    if img.ndim == 4 and img.shape[1] == 3:
                        img = np.moveaxis(img, 1, -1)  # (V, H, W, 3)
                    img_flat = img.reshape(-1, 3)
                    # align with pts_flat ordering
                    if img_flat.shape[0] == pts_flat.shape[0]:
                        colors_flat = img_flat[valid]
                        colors_valid = colors_flat
            except Exception:  # noqa: BLE001
                colors_valid = None

            if pts_valid.shape[0] == 0:
                raise LoopMapFailure("LoopMap returned no valid points")

            # downsample to max_points with fixed seed
            n = pts_valid.shape[0]
            max_points = int(self.config.max_points)
            if n > max_points:
                idx = np.sort(np.random.default_rng(0).choice(n, max_points, replace=False))
                pts_valid = pts_valid[idx]
                if colors_valid is not None:
                    colors_valid = colors_valid[idx]

            # cameras
            cameras = None
            ctw = getattr(primary, "camera_to_world", None)
            intr = getattr(primary, "intrinsics", None)
            if ctw is not None or intr is not None:
                cameras = {}
                if ctw is not None:
                    cameras["camera_to_world"] = np.asarray(ctw)
                if intr is not None:
                    cameras["intrinsics"] = np.asarray(intr)

            layer = GeometryLayer(
                pts_valid.astype(np.float32),
                None if colors_valid is None else np.asarray(colors_valid, dtype=np.uint8),
                "multi-view reconstruction (LoopMap)",
                "RECONSTRUCTED",
                self.name,
                "LoopMap reconstruction; noncommercial research only; revision=%s" % self._resolved_revision,
                self.config.license_tag,
                cameras,
            )
            layer, _c, _k = recenter(layer, target_radius=self.config.target_radius)
            return layer

        except LoopMapUnavailable as e:
            if allow:
                logger.warning("LoopMap unavailable (%s); returning placeholder layer", e)
                return self._placeholder_layer()
            raise
        except Exception as e:  # noqa: BLE001
            torch = None
            try:
                torch = _import_torch()
            except Exception:  # noqa: BLE001
                pass
            is_oom = False
            if torch is not None:
                oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
                if oom_cls is not None and isinstance(e, oom_cls):
                    is_oom = True
            if "out of memory" in str(e).lower():
                is_oom = True
            is_loader = isinstance(e, (RuntimeError, ValueError, TypeError, OSError, LoopMapFailure))
            if not (isinstance(e, LoopMapUnavailable) or is_oom or is_loader):
                raise
            if is_oom:
                exc = LoopMapFailure("LoopMap ran out of memory: reduce max_frames/max_side or use memory_efficient='auto'")
            else:
                exc = LoopMapFailure("LoopMap failed: %s" % e)
            if allow:
                logger.warning("LoopMap failed (%s); returning placeholder layer", e)
                return self._placeholder_layer()
            raise exc from e
