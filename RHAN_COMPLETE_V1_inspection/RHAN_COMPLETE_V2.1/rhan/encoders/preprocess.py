"""Image decoding / preprocessing with hash binding at the moment of decode.

The sha256 recorded for an image is computed over the very bytes that are decoded, so the feature
cannot belong to a different file than the hash claims.
"""
from __future__ import annotations

import io
from typing import Tuple

import numpy as np
import torch
from PIL import Image

from ..ledger.binding import hash_file_bytes
from .adapters import IMAGENET_MEAN, IMAGENET_STD


def decode_bytes(data: bytes) -> Image.Image:
    im = Image.open(io.BytesIO(data))
    im.load()
    return im.convert("RGB")


def preprocess_image(im: Image.Image, size: int = 224, mode: str = "resize_squash") -> np.ndarray:
    """Return float32 CHW in [0,1] (before normalisation)."""
    if mode == "resize_squash":
        im = im.resize((size, size), Image.BICUBIC)
    elif mode == "resize_crop":                       # Stage-0A parity: Resize(256)/CenterCrop(224) scaled to `size`
        # torchvision's arithmetic, which Stage 0A used: the long side is truncated and the crop
        # offset rounded. Rounding the other way shifted every crop by up to a pixel.
        short = int(round(size * 256 / 224))
        w, h = im.size
        new = (short, int(short * h / w)) if w <= h else (int(short * w / h), short)
        im = im.resize(new, Image.BICUBIC)
        w, h = im.size
        l, t = int(round((w - size) / 2.0)), int(round((h - size) / 2.0))
        im = im.crop((l, t, l + size, t + size))
    elif mode == "letterbox":
        w, h = im.size
        s = size / max(w, h)
        im2 = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
        canvas = Image.new("RGB", (size, size), (124, 116, 104))
        canvas.paste(im2, ((size - im2.size[0]) // 2, (size - im2.size[1]) // 2))
        im = canvas
    else:
        raise ValueError(mode)
    return np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0


def normalise(batch: torch.Tensor) -> torch.Tensor:
    m = torch.tensor(IMAGENET_MEAN, dtype=batch.dtype, device=batch.device).view(1, 3, 1, 1)
    s = torch.tensor(IMAGENET_STD, dtype=batch.dtype, device=batch.device).view(1, 3, 1, 1)
    return (batch - m) / s


def load_and_hash(path_or_bytes, size: int = 224, mode: str = "resize_squash") -> Tuple[np.ndarray, str, Tuple[int, int]]:
    """-> (CHW float32 [0,1], file-bytes sha256, original (H, W))"""
    data = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else open(path_or_bytes, "rb").read()
    im = decode_bytes(bytes(data))
    return preprocess_image(im, size, mode), hash_file_bytes(bytes(data)), (im.size[1], im.size[0])


def preprocess_id(size: int, mode: str) -> str:
    tag = "resize_crop.tv" if mode == "resize_crop" else mode       # old resize_crop caches are not reusable
    return f"{tag}-{size}-imagenet-norm-bicubic-pil"
