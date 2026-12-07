"""Pose-aware object encoder: a view-invariant *identity* code and a *view* code that must explain the camera.

Training signal (all from sequence structure, no class labels required):
* InfoNCE over identity codes — two views of the same object are positives, other objects in the batch negatives;
* a pose-regression loss on the view code — the view code has to carry the viewpoint, so the identity code
  is free to discard it (a light-weight disentanglement; we make no claim it is fully disentangled).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..core.config import BaseConfig
from ..core.types import CameraView
from ..training import SessionManager, StageTrainer, TensorDictDataset, TrainConfig
from ..training import gpu
from ..training.spawn import ddp_spawnable
from ..training.trainer import TrainResult


def camera_pose_features(cam: CameraView) -> np.ndarray:
    """7-d absolute pose descriptor: unit direction of the camera centre (3), log distance (1), optical axis (3)."""
    c = cam.center()
    d = float(np.linalg.norm(c)) + 1e-9
    return np.concatenate([c / d, [np.log(d)], cam.axis()]).astype(np.float32)


@dataclass(frozen=True)
class ObjectEncoderConfig(BaseConfig):
    in_dim: int = 768
    id_dim: int = 64
    view_dim: int = 16
    pose_dim: int = 7
    hidden: int = 256
    temperature: float = 0.1
    pose_weight: float = 0.5


class ObjectEncoder(nn.Module):
    def __init__(self, cfg: ObjectEncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("mu", torch.zeros(cfg.in_dim))
        self.register_buffer("sd", torch.ones(cfg.in_dim))
        self.register_buffer("fitted", torch.zeros(()))
        self.trunk = nn.Sequential(nn.Linear(cfg.in_dim, cfg.hidden), nn.GELU(), nn.Linear(cfg.hidden, cfg.hidden), nn.GELU())
        self.id_head = nn.Linear(cfg.hidden, cfg.id_dim)
        self.view_head = nn.Linear(cfg.hidden, cfg.view_dim)
        self.pose_pred = nn.Linear(cfg.view_dim, cfg.pose_dim)

    @torch.no_grad()
    def fit_normalizer(self, x: torch.Tensor) -> None:
        self.mu.copy_(x.mean(0))
        self.sd.copy_(x.std(0) + 1e-6)
        self.fitted.fill_(1.0)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if float(self.fitted) == 0.0:
            raise RuntimeError("ObjectEncoder.fit_normalizer must be called on TRAIN features first")
        h = self.trunk((x - self.mu) / self.sd)
        z_id = F.normalize(self.id_head(h), dim=-1)
        z_view = self.view_head(h)
        return {"id": z_id, "view": z_view, "pose": self.pose_pred(z_view)}

    @torch.no_grad()
    def embed(self, x: np.ndarray) -> np.ndarray:
        self.eval()
        return self(torch.from_numpy(np.asarray(x, np.float32)))["id"].numpy()


def info_nce(a: torch.Tensor, b: torch.Tensor, temperature: float) -> torch.Tensor:
    """Symmetric InfoNCE; row i of ``a`` is the positive of row i of ``b``. Objects sharing an identity inside one
    batch would be false negatives — the sampler must draw distinct objects (documented in the training script)."""
    logits = a @ b.T / temperature
    t = torch.arange(len(a), device=a.device)
    return 0.5 * (F.cross_entropy(logits, t) + F.cross_entropy(logits.T, t))


@ddp_spawnable
def train_object_encoder(xa: np.ndarray, xb: np.ndarray, pose_a: np.ndarray, pose_b: np.ndarray, x_val: Tuple[np.ndarray, np.ndarray],
                         cfg: ObjectEncoderConfig, train_cfg: TrainConfig, run_dir: str | Path,
                         session: Optional[SessionManager] = None, store=None) -> Tuple[ObjectEncoder, TrainResult]:
    """(xa[i], xb[i]) are two views of object i; pose_* are camera_pose_features of those views."""
    torch.manual_seed(train_cfg.seed)
    model = ObjectEncoder(cfg)
    ta, tb = torch.from_numpy(np.asarray(xa, np.float32)), torch.from_numpy(np.asarray(xb, np.float32))
    model.fit_normalizer(torch.cat([ta, tb]))
    ds = TensorDictDataset(a=ta, b=tb, pa=torch.from_numpy(np.asarray(pose_a, np.float32)),
                           pb=torch.from_numpy(np.asarray(pose_b, np.float32)))
    va, vb = [torch.from_numpy(np.asarray(v, np.float32)) for v in x_val]

    def loss_fn(m, bt):
        oa, ob = m(bt["a"]), m(bt["b"])
        nce = info_nce(oa["id"], ob["id"], cfg.temperature)
        pose = 0.5 * (F.mse_loss(oa["pose"], bt["pa"]) + F.mse_loss(ob["pose"], bt["pb"]))
        return nce + cfg.pose_weight * pose, {"nce": nce.item(), "pose": pose.item()}

    def eval_fn(m):
        va_, vb_ = gpu.to_model_device(m, (va, vb))
        oa, ob = m(va_), m(vb_)
        return {"val_loss": float(info_nce(oa["id"], ob["id"], cfg.temperature)),
                "val_top1": float(((oa["id"] @ ob["id"].T).argmax(1) == torch.arange(len(va_), device=oa["id"].device)).float().mean())}

    tr = StageTrainer(model, ds, loss_fn, train_cfg, run_dir, eval_fn=eval_fn, data_hash=ds.content_hash(), session=session, store=store)
    res = tr.fit()
    if res.status == "DONE":
        tr.load_best_weights()
    return model, res
