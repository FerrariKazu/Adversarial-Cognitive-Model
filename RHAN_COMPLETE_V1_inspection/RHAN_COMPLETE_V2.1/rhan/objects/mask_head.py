"""Learned foreground-mask head on frozen patch tokens (the 'predicted mask' arm).

Trained with ground-truth masks as *supervision targets* on TRAIN sequences only; at inference it is the
only mask source allowed in production (MaskSource.PREDICTED).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch import nn

from ..training import SessionManager, StageTrainer, TensorDictDataset, TrainConfig
from ..training import gpu
from ..training.spawn import ddp_spawnable
from ..training.trainer import TrainResult


class PatchMaskHead(nn.Module):
    def __init__(self, dim: int, side: int, hidden: int = 64):
        super().__init__()
        self.side = side
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, hidden)
        self.conv = nn.Sequential(nn.GELU(), nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU(), nn.Conv2d(hidden, 1, 1))

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        B, P, _ = patches.shape
        h = self.proj(self.norm(patches)).transpose(1, 2).reshape(B, -1, self.side, self.side)
        return self.conv(h).reshape(B, P)


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(logits)
    inter = (p * target).sum(1)
    return (1 - (2 * inter + eps) / (p.sum(1) + target.sum(1) + eps)).mean()


def mask_iou(pred_bin: torch.Tensor, gt: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    inter = (pred_bin * gt).sum(1)
    union = ((pred_bin + gt) > 0).float().sum(1)
    return (inter + eps) / (union + eps)


@ddp_spawnable
def train_mask_head(p_tr: np.ndarray, m_tr: np.ndarray, p_val: np.ndarray, m_val: np.ndarray, side: int,
                    cfg: TrainConfig, run_dir: str | Path, hidden: int = 64, session: Optional[SessionManager] = None,
                    store=None) -> Tuple[PatchMaskHead, TrainResult]:
    """``m_*`` are GT masks used as training/validation TARGETS (supervision) — never as features."""
    torch.manual_seed(cfg.seed)
    dim = p_tr.shape[-1]
    model = PatchMaskHead(dim, side, hidden)
    ds = TensorDictDataset(p=torch.from_numpy(np.asarray(p_tr, np.float32)),
                           m=torch.from_numpy(np.asarray(m_tr, np.float32)).reshape(len(m_tr), -1))
    pv = torch.from_numpy(np.asarray(p_val, np.float32))
    mv = torch.from_numpy(np.asarray(m_val, np.float32)).reshape(len(m_val), -1)

    def loss_fn(m, b):
        lg = m(b["p"])
        loss = nn.functional.binary_cross_entropy_with_logits(lg, b["m"]) + dice_loss(lg, b["m"])
        return loss, {"iou": mask_iou((lg > 0).float(), b["m"]).mean().item()}

    def eval_fn(m):
        pv_, mv_ = gpu.to_model_device(m, (pv, mv))
        lg = m(pv_)
        l = nn.functional.binary_cross_entropy_with_logits(lg, mv_) + dice_loss(lg, mv_)
        return {"val_loss": float(l), "val_iou": float(mask_iou((lg > 0).float(), mv_).mean())}

    tr = StageTrainer(model, ds, loss_fn, cfg, run_dir, eval_fn=eval_fn, data_hash=ds.content_hash(), session=session, store=store)
    res = tr.fit()
    if res.status == "DONE":
        tr.load_best_weights()
    return model, res
