"""Object-centric pooling baselines over frozen patch tokens (W1 comparison arms).

All functions are pure tensor/numpy operations; WHERE a mask came from is tracked separately by
``rhan.objects.masks`` (MaskSource) — pooling itself never decides.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import torch


def mask_pool(patches: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mask-weighted mean of patch tokens. patches (B,P,D); mask (B,P) in [0,1].
    Returns (pooled (B,D), empty (B,) bool). Empty masks fall back to the global mean and are FLAGGED."""
    m = mask.clamp(0, 1).to(patches.dtype)
    s = m.sum(1, keepdim=True)
    empty = (s.squeeze(1) < 1e-3)
    pooled = (patches * m.unsqueeze(-1)).sum(1) / (s + eps)
    fallback = patches.mean(1)
    pooled = torch.where(empty.unsqueeze(-1), fallback, pooled)
    return pooled, empty


def box_from_mask(mask: torch.Tensor, side: int, thr: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalised xyxy box of the thresholded mask. mask (B,P). Returns (boxes (B,4), valid (B,) bool).
    Invalid (empty) boxes are the full image and flagged."""
    B = mask.shape[0]
    m = (mask.reshape(B, side, side) > thr)
    rows, cols = m.any(2), m.any(1)
    valid = rows.any(1)
    idx = torch.arange(side, device=mask.device).float()
    big = torch.full_like(idx, 1e9)
    y0 = torch.where(rows, idx, big).min(1).values
    y1 = torch.where(rows, idx, -big).max(1).values + 1
    x0 = torch.where(cols, idx, big).min(1).values
    x1 = torch.where(cols, idx, -big).max(1).values + 1
    box = torch.stack([x0, y0, x1, y1], 1) / side
    full = torch.tensor([0.0, 0.0, 1.0, 1.0], device=mask.device).expand(B, 4)
    return torch.where(valid.unsqueeze(1), box, full), valid


def box_to_mask(box: torch.Tensor, side: int) -> torch.Tensor:
    """Binary patch mask (B,P) of patches whose centres fall inside a normalised xyxy box (B,4)."""
    c = (torch.arange(side, device=box.device).float() + 0.5) / side
    xs, ys = c.view(1, 1, side), c.view(1, side, 1)
    x0, y0, x1, y1 = [box[:, i].view(-1, 1, 1) for i in range(4)]
    m = ((xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)).float()
    return m.reshape(box.shape[0], -1)


def roi_pool(patches: torch.Tensor, box: torch.Tensor, side: int) -> torch.Tensor:
    """Mean of patch tokens inside a box (box-only baseline: includes background inside the box)."""
    pooled, _ = mask_pool(patches, box_to_mask(box, side))
    return pooled


def centroid_from_mask(mask: torch.Tensor, side: int) -> torch.Tensor:
    B = mask.shape[0]
    m = mask.reshape(B, side, side).clamp(0, 1)
    c = (torch.arange(side, device=mask.device).float() + 0.5) / side
    s = m.sum((1, 2)).clamp(min=1e-6)
    cx = (m.sum(1) * c).sum(1) / s
    cy = (m.sum(2) * c).sum(1) / s
    return torch.stack([cx, cy], 1)


def iou_boxes(a: np.ndarray, b: np.ndarray) -> float:
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(ix1 - ix0, 0.0) * max(iy1 - iy0, 0.0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 1e-12 else 0.0
