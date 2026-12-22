"""Slot Attention over frozen patch features (DINOSAUR-style feature-reconstruction objective).

Architecture: Locatello et al. (2020) Slot Attention encoder + spatial-broadcast MLP decoder that
reconstructs the (frozen, standardised) patch features, with per-slot alpha masks.  The objective is
unsupervised feature reconstruction; ``supervised_weight>0`` adds an *optional* Hungarian-matched mask loss
that uses ground-truth masks as TRAINING targets only.

This is our own compact re-implementation of published ideas; it has not been trained on real data.
Slot Attention is known to be sensitive to seeds/hyper-parameters — the evaluation reports matched IoU
against a random-partition baseline and per-seed variability rather than a single number.
Finding on our synthetic fixture (4 seeds, 1200 steps): unsupervised matched IoU 0.48-0.63 (mean 0.58) vs 0.157 for
a random partition; the optional supervised-mask loss (weight 1.0 from step 0) was WORSE (mean 0.455), so its default is 0
and it is not recommended without further study.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn

from ..core.config import BaseConfig
from ..training import SessionManager, StageTrainer, TensorDictDataset, TrainConfig
from ..training import gpu
from ..training.trainer import TrainResult


@dataclass(frozen=True)
class SlotConfig(BaseConfig):
    in_dim: int = 768
    side: int = 16
    n_slots: int = 5
    slot_dim: int = 128
    iters: int = 3
    decoder_hidden: int = 256
    init_noise: float = 0.5
    supervised_weight: float = 0.0       # 0 = purely unsupervised


def soft_grid(side: int) -> torch.Tensor:
    """(P,4) soft position features [x, y, 1-x, 1-y] (Locatello et al. 2020 'soft position embedding' input)."""
    c = (torch.arange(side).float() + 0.5) / side
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([xx, yy, 1 - xx, 1 - yy], -1).reshape(side * side, 4)


class SlotAttention(nn.Module):
    def __init__(self, in_dim: int, slot_dim: int, n_slots: int, iters: int = 3, init_noise: float = 0.5, eps: float = 1e-8,
                 side: int = 0):
        super().__init__()
        self.register_buffer("grid", soft_grid(side) if side else torch.zeros(0, 4))
        self.pos_in = nn.Linear(4, in_dim) if side else None
        self.n_slots, self.iters, self.eps, self.init_noise, self.slot_dim = n_slots, iters, eps, init_noise, slot_dim
        self.norm_in = nn.LayerNorm(in_dim)
        self.k = nn.Linear(in_dim, slot_dim, bias=False)
        self.v = nn.Linear(in_dim, slot_dim, bias=False)
        self.q = nn.Linear(slot_dim, slot_dim, bias=False)
        self.norm_slots = nn.LayerNorm(slot_dim)
        self.gru = nn.GRUCell(slot_dim, slot_dim)
        self.mlp = nn.Sequential(nn.LayerNorm(slot_dim), nn.Linear(slot_dim, 2 * slot_dim), nn.ReLU(), nn.Linear(2 * slot_dim, slot_dim))
        self.init = nn.Parameter(torch.randn(n_slots, slot_dim) * 0.5)    # learned, per-slot (breaks symmetry)
        self.scale = slot_dim ** -0.5

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, P, _ = x.shape
        x = self.norm_in(x)
        if self.pos_in is not None:
            x = x + self.pos_in(self.grid)                       # position information the slots can encode
        k, v = self.k(x), self.v(x)
        slots = self.init.unsqueeze(0).expand(B, -1, -1)
        if self.training and self.init_noise > 0:
            slots = slots + self.init_noise * torch.randn_like(slots)
        attn = None
        for _ in range(self.iters):
            prev = slots
            q = self.q(self.norm_slots(slots))
            logits = torch.einsum("bkd,bpd->bkp", q, k) * self.scale
            attn = torch.softmax(logits, dim=1) + self.eps                    # competition over slots
            w = attn / attn.sum(-1, keepdim=True)
            upd = torch.einsum("bkp,bpd->bkd", w, v)
            slots = self.gru(upd.reshape(-1, self.slot_dim), prev.reshape(-1, self.slot_dim)).reshape(B, self.n_slots, -1)
            slots = slots + self.mlp(slots)
        return slots, attn


class SlotDecoder(nn.Module):
    def __init__(self, slot_dim: int, side: int, out_dim: int, hidden: int):
        super().__init__()
        self.register_buffer("grid", soft_grid(side))
        self.pos_lin = nn.Linear(4, slot_dim)
        self.mlp = nn.Sequential(nn.Linear(slot_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, out_dim + 1))

    def forward(self, slots: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = slots.unsqueeze(2) + self.pos_lin(self.grid)[None, None]      # B,K,P,Sd
        out = self.mlp(h)
        alpha = torch.softmax(out[..., -1], dim=1)              # B,K,P
        recon = (alpha.unsqueeze(-1) * out[..., :-1]).sum(1)    # B,P,D
        return recon, alpha


class SlotAutoencoder(nn.Module):
    def __init__(self, cfg: SlotConfig):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("mu", torch.zeros(cfg.in_dim))
        self.register_buffer("sd", torch.ones(cfg.in_dim))
        self.register_buffer("fitted", torch.zeros(()))
        self.sa = SlotAttention(cfg.in_dim, cfg.slot_dim, cfg.n_slots, cfg.iters, cfg.init_noise, side=cfg.side)
        self.dec = SlotDecoder(cfg.slot_dim, cfg.side, cfg.in_dim, cfg.decoder_hidden)

    @torch.no_grad()
    def fit_normalizer(self, patches: torch.Tensor) -> None:
        flat = patches.reshape(-1, patches.shape[-1])
        self.mu.copy_(flat.mean(0))
        self.sd.copy_(flat.std(0) + 1e-6)
        self.fitted.fill_(1.0)

    def forward(self, patches: torch.Tensor) -> Dict[str, torch.Tensor]:
        if float(self.fitted) == 0.0:
            raise RuntimeError("SlotAutoencoder.fit_normalizer must be called on TRAIN patches first")
        x = (patches - self.mu) / self.sd
        slots, attn = self.sa(x)
        recon, alpha = self.dec(slots)
        return {"recon": recon, "target": x, "alpha": alpha, "attn": attn, "slots": slots}

    @torch.no_grad()
    def infer(self, patches: torch.Tensor) -> Dict[str, torch.Tensor]:
        was = self.training
        self.eval()
        out = self(patches)
        self.train(was)
        return out


# --------------------------------------------------------------------------------------------- evaluation helpers
def matched_iou(alpha: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Hungarian-matched IoU of hard slot masks (argmax over slots) to GT object masks.
    alpha (B,K,P); gt (B,M,P) in {0,1}.  Returns per-object IoU (B,M); each GT object is matched to a distinct slot."""
    B, K, P = alpha.shape
    M = gt.shape[1]
    hard = np.eye(K)[alpha.argmax(1)].transpose(0, 2, 1)           # B,K,P one-hot over slots
    out = np.zeros((B, M))
    for b in range(B):
        inter = hard[b] @ gt[b].T                                   # K,M
        union = hard[b].sum(1)[:, None] + gt[b].sum(1)[None] - inter
        iou = inter / np.maximum(union, 1e-9)
        r, c = linear_sum_assignment(-iou)
        for ri, ci in zip(r, c):
            out[b, ci] = iou[ri, ci]
    return out


def random_partition_iou(gt: np.ndarray, n_slots: int, seed: int = 0) -> np.ndarray:
    """Baseline: assign every patch to a uniformly random slot (the 'no segmentation signal' reference)."""
    rng = np.random.default_rng(seed)
    B, M, P = gt.shape
    a = np.zeros((B, n_slots, P))
    idx = rng.integers(0, n_slots, (B, P))
    for b in range(B):
        a[b, idx[b], np.arange(P)] = 1.0
    return matched_iou(a, gt)


def supervised_mask_loss(alpha: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Hungarian-matched BCE between slot alpha masks and GT object masks (TRAINING targets only)."""
    B, K, P = alpha.shape
    a = alpha.clamp(1e-6, 1 - 1e-6)
    losses = []
    for b in range(B):
        with torch.no_grad():
            cost = -(a[b] @ gt[b].T) / (a[b].sum(1, keepdim=True) + gt[b].sum(1)[None] + 1e-6)
            r, c = linear_sum_assignment(cost.cpu().numpy())
        la = torch.nn.functional.binary_cross_entropy(a[b][r], gt[b][c])
        losses.append(la)
    return torch.stack(losses).mean()


def train_slot_autoencoder(patches_tr: np.ndarray, patches_val: np.ndarray, cfg: SlotConfig, train_cfg: TrainConfig,
                           run_dir: str | Path, gt_tr: Optional[np.ndarray] = None, gt_val: Optional[np.ndarray] = None,
                           session: Optional[SessionManager] = None, store=None) -> Tuple[SlotAutoencoder, TrainResult]:
    # NOTE: forced to CPU for deterministic mask supervision (GPU floating point failed the regression threshold); small model, acceptable.
    train_cfg = train_cfg.with_overrides(device="cpu")
    torch.manual_seed(train_cfg.seed)
    model = SlotAutoencoder(cfg)
    pt = torch.from_numpy(np.asarray(patches_tr, np.float32))
    model.fit_normalizer(pt)
    tensors = {"p": pt}
    use_sup = cfg.supervised_weight > 0
    if use_sup:
        if gt_tr is None or gt_val is None:
            raise ValueError("supervised_weight>0 requires GT masks for TRAIN and VAL (training targets)")
        tensors["g"] = torch.from_numpy(np.asarray(gt_tr, np.float32))
    ds = TensorDictDataset(**tensors)
    pv = torch.from_numpy(np.asarray(patches_val, np.float32))

    def loss_fn(m, b):
        o = m(b["p"])
        rec = torch.nn.functional.mse_loss(o["recon"], o["target"])
        loss = rec
        met = {"recon": rec.item()}
        if use_sup:
            sl = supervised_mask_loss(o["alpha"], b["g"])
            loss = loss + cfg.supervised_weight * sl
            met["sup"] = sl.item()
        return loss, met

    def eval_fn(m):
        pv_ = gpu.to_model_device(m, pv)
        o = m(pv_)
        met = {"val_loss": float(torch.nn.functional.mse_loss(o["recon"], o["target"]))}
        if gt_val is not None:
            iou = matched_iou(o["alpha"].cpu().numpy(), np.asarray(gt_val, np.float32))
            met["val_matched_iou"] = float(iou.mean())
        return met

    tr = StageTrainer(model, ds, loss_fn, train_cfg, run_dir, eval_fn=eval_fn, data_hash=ds.content_hash(), session=session,
                      store=store)
    res = tr.fit()
    if res.status == "DONE":
        tr.load_best_weights()
    return model, res
