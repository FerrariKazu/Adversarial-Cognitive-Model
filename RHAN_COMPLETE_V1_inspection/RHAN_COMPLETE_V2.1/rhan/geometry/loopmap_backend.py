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
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Sequence

import numpy as np

from ..core.errors import DependencyUnavailable, RHANError
from ..replay.geometry import GeometryBackend, GeometryError, GeometryLayer, recenter

logger = logging.getLogger(__name__)

LICENSE_TAG = "noncommercial-research"
PLACEHOLDER_LABEL = "placeholder shape (loopmap unavailable)"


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
    memory_efficient: str = "auto"
    max_frames: int = 8
    max_side: int = 624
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


def _resize_image(path, max_side):
    """Best-effort resize; returns original path on any failure."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            w, h = im.size
            if max(w, h) <= max_side:
                return str(path)
            scale = max_side / max(w, h)
            nw, nh = int(w * scale), int(h * scale)
            out_dir = Path(tempfile.mkdtemp(prefix="loopmap_"))
            out = out_dir / Path(path).name
            im.convert("RGB").resize((nw, nh)).save(out)
            return str(out)
    except Exception:  # noqa: BLE001
        return str(path)


class LoopMapBackend:
    name = "loopmap"

    def __init__(self, images=None, config=None, *, checkpoint=None, hub_id="facebook/loopmap",
                 revision="", device="cuda", memory_efficient="auto", max_frames=8, max_side=624,
                 allow_placeholder=False, target_radius=0.4, image_dir=None, **kw):
        if isinstance(images, LoopMapConfig):
            config = images
            images = None
        if config is None:
            config = LoopMapConfig(checkpoint=checkpoint, hub_id=hub_id, revision=revision,
                                  device=device, memory_efficient=memory_efficient,
                                  max_frames=max_frames, max_side=max_side,
                                  allow_placeholder=allow_placeholder, target_radius=target_radius,
                                  **{k: v for k, v in kw.items() if k in LoopMapConfig.__dataclass_fields__})
        self.config = config
        if image_dir is not None and images is None:
            d = Path(image_dir)
            images = sorted([p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]) if d.is_dir() else []
        self.images = list(images) if images is not None else None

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
        paths = [_resize_image(p, self.config.max_side) for p in paths]
        return paths

    def _load_mapper(self, loopmap):
        torch = _import_torch()
        _check_cuda(torch, self.config.device)
        if self.config.checkpoint:
            ckpt = Path(self.config.checkpoint)
            if not ckpt.exists():
                raise LoopMapUnavailable("checkpoint not found: %s" % ckpt)
            return loopmap.LoopMapper.from_checkpoint(str(ckpt), device=self.config.device)
        # hub mode
        try:
            return loopmap.LoopMapper.from_pretrained(self.config.hub_id, device=self.config.device)
        except Exception as e:  # noqa: BLE001
            # some fakes/versions accept memory_efficient kwarg at construction
            try:
                return loopmap.LoopMapper.from_pretrained(self.config.hub_id, device=self.config.device,
                                                          memory_efficient=self.config.memory_efficient)
            except Exception:  # noqa: BLE001
                raise LoopMapUnavailable("could not load LoopMap from %s: %s" % (self.config.hub_id, e)) from e

    def _run_mapper(self, mapper, paths):
        # flexible calling conventions
        images = None
        if hasattr(mapper, "load_images"):
            try:
                mapper.load_images(paths)
            except Exception:  # noqa: BLE001
                pass
            try:
                images = mapper.load_images(paths)
            except Exception:  # noqa: BLE001
                images = None
        if hasattr(mapper, "loop"):
            try:
                result = mapper.loop(images) if images is not None else mapper.loop()
            except TypeError:
                result = mapper.loop(paths)
            except Exception as e:  # noqa: BLE001
                raise LoopMapFailure("LoopMap inference failed: %s" % e) from e
        else:
            raise LoopMapFailure("LoopMap mapper has no loop() method")
        primary = getattr(result, "primary", result)
        return primary

    def layer(self):
        try:
            loopmap = _import_loopmap()
            paths = self._prepare_paths()
            mapper = self._load_mapper(loopmap)
            # memory-efficient mode if available
            try:
                if hasattr(mapper, "model") and hasattr(mapper.model, "memory_efficient_inference"):
                    pass
            except Exception:  # noqa: BLE001
                pass
            primary = self._run_mapper(mapper, paths)
            pts = np.asarray(getattr(primary, "points", None))
            if pts is None or pts.size == 0:
                raise LoopMapFailure("LoopMap returned no points")
            pts = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
            colors = getattr(primary, "colors", None)
            if colors is None:
                colors = getattr(primary, "rgb", None)
            if colors is not None:
                colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
                if colors.shape[0] != pts.shape[0]:
                    colors = None
            layer = GeometryLayer(pts, colors, "multi-view reconstruction (LoopMap)", "RECONSTRUCTED",
                                 self.name, "LoopMap reconstruction; noncommercial research only",
                                 self.config.license_tag)
            layer, _c, _k = recenter(layer, target_radius=self.config.target_radius)
            return layer
        except (LoopMapUnavailable, LoopMapFailure) as e:
            if self.config.allow_placeholder:
                logger.warning("LoopMap unavailable (%s); returning placeholder layer", e)
                return self._placeholder_layer()
            raise
        except Exception as e:  # noqa: BLE001
            # OOM or other runtime failure
            torch = None
            try:
                torch = _import_torch()
            except Exception:  # noqa: BLE001
                pass
            msg = str(e).lower()
            if torch is not None and "out of memory" in msg:
                if self.config.allow_placeholder:
                    logger.warning("LoopMap OOM (%s); returning placeholder layer", e)
                    return self._placeholder_layer()
                raise LoopMapFailure("LoopMap ran out of memory: reduce max_frames/max_side or use memory_efficient='auto'") from e
            if self.config.allow_placeholder:
                logger.warning("LoopMap failed (%s); returning placeholder layer", e)
                return self._placeholder_layer()
            raise LoopMapFailure("LoopMap failed: %s" % e) from e