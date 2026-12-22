"""Evidential (Dirichlet) head — Sensoy et al. (2018) expected-cross-entropy loss with KL annealing.

Output evidence e_k >= 0 (softplus), alpha_k = e_k + 1, strength S = sum alpha, mean probability alpha/S, vacuity u = C/S.
Known limitations (documented, not hidden): evidential uncertainty can be mis-calibrated and is not guaranteed to
reflect epistemic uncertainty; here it is an *uncertainty descriptor* (UNVALIDATED) until a certificate says otherwise.
The annealing counter is a registered buffer so training resumes exactly.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.nn import functional as F

from ..perception.heads import HeadConfig, SemanticHead
from ..training import SessionManager, StageTrainer, TensorDictDataset, TrainConfig
from ..training import gpu
from ..training.trainer import TrainResult


class EvidentialHead(SemanticHead):
    def __init__(self, cfg: HeadConfig, anneal_steps: int = 200, kl_weight: float = 1.0):
        super().__init__(cfg)
        self.anneal_steps, self.kl_weight = anneal_steps, kl_weight
        self.register_buffer("step_buf", torch.zeros(()))

    def evidence(self, x, cond=None):
        return F.softplus(super().forward(x, cond))

    def forward(self, x, cond=None):                      # "logits" = log of Dirichlet mean (usable by the W2/W3 pipeline)
        a = self.evidence(x, cond) + 1.0
        return torch.log(a / a.sum(-1, keepdim=True))

    def dirichlet(self, x, cond=None):
        a = self.evidence(x, cond) + 1.0
        S = a.sum(-1)
        return a, S, a.shape[-1] / S

    @torch.no_grad()
    def uncertainty_np(self, x: np.ndarray, cond: Optional[np.ndarray] = None):
        self.eval()
        xt = torch.from_numpy(np.asarray(x, np.float32))
        ct = None if cond is None else torch.from_numpy(np.asarray(cond, np.float32))
        a, S, u = self.dirichlet(xt, ct)
        return {"alpha": a.numpy(), "strength": S.numpy(), "vacuity": u.numpy(), "probs": (a / S.unsqueeze(-1)).numpy()}


def _kl_dirichlet_to_uniform(alpha: torch.Tensor) -> torch.Tensor:
    C = alpha.shape[-1]
    S = alpha.sum(-1, keepdim=True)
    lnB = torch.lgamma(S.squeeze(-1)) - torch.lgamma(alpha).sum(-1)
    lnB_uni = -torch.lgamma(torch.tensor(float(C)))
    dg = ((alpha - 1) * (torch.digamma(alpha) - torch.digamma(S))).sum(-1)
    return lnB + lnB_uni + dg


def evidential_loss(alpha: torch.Tensor, y: torch.Tensor, kl_coef: float) -> torch.Tensor:
    C = alpha.shape[-1]
    oh = F.one_hot(y, C).float()
    S = alpha.sum(-1, keepdim=True)
    ece_term = (oh * (torch.digamma(S) - torch.digamma(alpha))).sum(-1)
    alpha_t = oh + (1 - oh) * alpha                       # remove the evidence for the true class before the KL regulariser
    return (ece_term + kl_coef * _kl_dirichlet_to_uniform(alpha_t)).mean()


def train_evidential_head(x_tr, y_tr, x_val, y_val, head_cfg: HeadConfig, train_cfg: TrainConfig, run_dir: str | Path,
                          anneal_steps: int = 200, kl_weight: float = 0.5, session: Optional[SessionManager] = None,
                          store=None) -> Tuple[EvidentialHead, TrainResult]:
    torch.manual_seed(train_cfg.seed)
    model = EvidentialHead(head_cfg, anneal_steps, kl_weight)
    xt = torch.from_numpy(np.asarray(x_tr, np.float32))
    model.fit_normalizer(xt)
    ds = TensorDictDataset(x=xt, y=torch.from_numpy(np.asarray(y_tr, np.int64)))
    xv, yv = torch.from_numpy(np.asarray(x_val, np.float32)), torch.from_numpy(np.asarray(y_val, np.int64))

    def loss_fn(m, b):
        m.step_buf += 1
        coef = float(min(1.0, m.step_buf.item() / max(m.anneal_steps, 1))) * m.kl_weight
        a = m.evidence(b["x"]) + 1.0
        return evidential_loss(a, b["y"], coef), {"acc": (a.argmax(1) == b["y"]).float().mean().item()}

    def eval_fn(m):
        xv_, yv_ = gpu.to_model_device(m, (xv, yv))
        a = m.evidence(xv_) + 1.0
        return {"val_loss": float(evidential_loss(a, yv_, m.kl_weight)), "val_acc": float((a.argmax(1) == yv_).float().mean())}

    tr = StageTrainer(model, ds, loss_fn, train_cfg, run_dir, eval_fn=eval_fn, data_hash=ds.content_hash(), session=session, store=store)
    res = tr.fit()
    if res.status == "DONE":
        tr.load_best_weights()
    return model, res
