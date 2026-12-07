"""W0 semantic heads on frozen features, with optional object conditioning (W1 appearance).

The head maps frozen-encoder features to class *logits*.  Everything downstream (W2 reliability) decides what
those logits mean; this module makes no calibration claim.  Input standardisation is fitted on training rows
only and stored in the module, so the head is a single self-contained object.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch import nn

from ..core.config import BaseConfig
from ..core.errors import ConfigError
from ..training import SessionManager, StageTrainer, TensorDictDataset, TrainConfig
from ..training import gpu
from ..training.spawn import ddp_spawnable
from ..training.trainer import TrainResult


@dataclass(frozen=True)
class HeadConfig(BaseConfig):
    in_dim: int = 768
    n_classes: int = 10
    kind: str = "linear"             # linear | mlp
    hidden: int = 512
    dropout: float = 0.1
    cond_dim: int = 0                # >0: concatenate an object-conditioning vector (e.g. mask-pooled appearance)
    label_smoothing: float = 0.0

    def validate(self) -> None:
        if self.kind not in ("linear", "mlp"):
            raise ConfigError(f"unknown head kind {self.kind!r}")


class SemanticHead(nn.Module):
    def __init__(self, cfg: HeadConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        d = cfg.in_dim + cfg.cond_dim
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))
        self.register_buffer("fitted", torch.zeros(()))
        if cfg.kind == "linear":
            self.net = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(d, cfg.n_classes))
        else:
            self.net = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(d, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout),
                                     nn.Linear(cfg.hidden, cfg.n_classes))

    @torch.no_grad()
    def fit_normalizer(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> None:
        z = x if cond is None else torch.cat([x, cond], 1)
        self.mu.copy_(z.mean(0))
        self.sd.copy_(z.std(0) + 1e-6)
        self.fitted.fill_(1.0)

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.cfg.cond_dim and cond is None:
            raise ValueError("this head is object-conditioned: pass the conditioning vector")
        z = x if not self.cfg.cond_dim else torch.cat([x, cond], 1)
        if float(self.fitted) == 0.0:
            raise RuntimeError("SemanticHead.fit_normalizer must be called on TRAIN features before use")
        return self.net((z - self.mu) / self.sd)

    @torch.no_grad()
    def logits_np(self, x: np.ndarray, cond: Optional[np.ndarray] = None, batch: int = 4096) -> np.ndarray:
        self.eval()
        out = []
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(np.asarray(x[i:i + batch], np.float32))
            cb = None if cond is None else torch.from_numpy(np.asarray(cond[i:i + batch], np.float32))
            out.append(self(xb, cb).double().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.cfg.n_classes))


@ddp_spawnable
def train_semantic_head(x_tr: np.ndarray, y_tr: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, head_cfg: HeadConfig,
                        train_cfg: TrainConfig, run_dir: str | Path, cond_tr: Optional[np.ndarray] = None,
                        cond_val: Optional[np.ndarray] = None, session: Optional[SessionManager] = None, store=None
                        ) -> Tuple[SemanticHead, TrainResult]:
    """Train (or resume) a head.  The best-by-validation-loss weights are returned (loaded from best.pt)."""
    torch.manual_seed(train_cfg.seed)
    model = SemanticHead(head_cfg)
    xt = torch.from_numpy(np.asarray(x_tr, np.float32))
    ct = None if cond_tr is None else torch.from_numpy(np.asarray(cond_tr, np.float32))
    model.fit_normalizer(xt, ct)
    tensors = {"x": xt, "y": torch.from_numpy(np.asarray(y_tr, np.int64))}
    if ct is not None:
        tensors["c"] = ct
    ds = TensorDictDataset(**tensors)
    xv = torch.from_numpy(np.asarray(x_val, np.float32))
    yv = torch.from_numpy(np.asarray(y_val, np.int64))
    cv = None if cond_val is None else torch.from_numpy(np.asarray(cond_val, np.float32))
    ls = head_cfg.label_smoothing

    def loss_fn(m, b):
        out = m(b["x"], b.get("c"))
        loss = nn.functional.cross_entropy(out, b["y"], label_smoothing=ls)
        return loss, {"acc": (out.argmax(1) == b["y"]).float().mean().item()}

    def eval_fn(m):
        x_, y_, c_ = gpu.to_model_device(m, (xv, yv, cv))                      # the validation tensors live on the CPU; the model is on cuda:N while training
        out = m(x_, c_)
        return {"val_loss": float(nn.functional.cross_entropy(out, y_)), "val_acc": float((out.argmax(1) == y_).float().mean())}

    tr = StageTrainer(model, ds, loss_fn, train_cfg, run_dir, eval_fn=eval_fn, data_hash=ds.content_hash(), session=session,
                      store=store)
    res = tr.fit()
    if res.status == "DONE":
        tr.load_best_weights()
    return model, res
