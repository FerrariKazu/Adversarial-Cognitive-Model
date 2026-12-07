"""Compact, decoder-free predictive latent world model (W4) and learned baselines.

Given a history of object observations (frozen-feature space) and a QUERY (camera pose at a later frame, optionally an action),
predict the observation-conditioned representation at the query: a heteroscedastic Gaussian over the feature residual relative to
the last observation, a visibility logit, and a structured latent ``z`` (history summary conditioned on the query).
No pixels are generated: targets are frozen DINOv2-style features, so there is no representation-collapse failure mode and no
collapse regulariser is needed (a SIGReg-style term would only matter if the target encoder were trainable — documented, not
implemented).

Modes: ``action_dim == 0``  -> W4-Passive (viewpoint change in a captured sequence; NOT physical dynamics);
       ``action_dim  > 0``  -> W4-Action (query additionally conditioned on an agent action; requires action-labelled data).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
from torch import nn

from ..core.config import BaseConfig


@dataclass(frozen=True)
class PredictorConfig(BaseConfig):
    feat_dim: int = 768
    pose_dim: int = 7
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_latent: int = 64
    action_dim: int = 0
    dropout: float = 0.1
    logvar_min: float = -6.0
    logvar_max: float = 3.0
    kind: str = "transformer"         # transformer | gru
    use_query_pose: bool = True       # False in W4-Action: the target pose is NOT given, only the action must explain it

    @property
    def mode(self) -> str:
        return "action" if self.action_dim > 0 else "passive"


class _Normalizer(nn.Module):
    """Feature/residual scales fitted on TRAIN windows only; stored in the checkpoint."""

    def __init__(self, D: int):
        super().__init__()
        self.register_buffer("x_mu", torch.zeros(D))
        self.register_buffer("x_sd", torch.ones(D))
        self.register_buffer("r_sd", torch.ones(D))
        self.register_buffer("fitted", torch.zeros(()))

    @torch.no_grad()
    def fit(self, last_x: torch.Tensor, tx: torch.Tensor) -> None:
        self.x_mu.copy_(last_x.mean(0))
        self.x_sd.copy_(last_x.std(0) + 1e-6)
        self.r_sd.copy_((tx - last_x).std(0) + 1e-6)
        self.fitted.fill_(1.0)


class WorldModel(nn.Module):
    def __init__(self, cfg: PredictorConfig):
        super().__init__()
        self.cfg = cfg
        self.norm = _Normalizer(cfg.feat_dim)
        tok_in = cfg.feat_dim + cfg.pose_dim + 2          # feature, pose, visibility, dt
        q_in = cfg.pose_dim * 2 + 1 + cfg.action_dim      # query pose, last pose, dt, action
        self.tok = nn.Linear(tok_in, cfg.d_model)
        self.qtok = nn.Linear(q_in, cfg.d_model)
        if cfg.kind == "transformer":
            layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.n_heads, 2 * cfg.d_model, cfg.dropout, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        else:
            self.gru = nn.GRU(cfg.d_model, cfg.d_model, batch_first=True)
            self.mix = nn.Sequential(nn.Linear(2 * cfg.d_model, cfg.d_model), nn.GELU())
        self.z = nn.Linear(cfg.d_model, cfg.d_latent)
        self.mu = nn.Linear(cfg.d_model, cfg.feat_dim)
        self.lv = nn.Linear(cfg.d_model, cfg.feat_dim)
        self.vis = nn.Linear(cfg.d_model, 1)
        nn.init.zeros_(self.mu.weight); nn.init.zeros_(self.mu.bias)       # start from persistence
        nn.init.zeros_(self.lv.weight); nn.init.zeros_(self.lv.bias)

    def forward(self, b: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if float(self.norm.fitted) == 0.0:
            raise RuntimeError("WorldModel.norm must be fitted on TRAIN windows first")
        cfg = self.cfg
        hx = (b["hx"] - self.norm.x_mu) / self.norm.x_sd
        tokens = self.tok(torch.cat([hx, b["hpose"], b["hvis"].unsqueeze(-1), b["hdt"].unsqueeze(-1)], -1))
        qpose = b["qpose"] if cfg.use_query_pose else torch.zeros_like(b["qpose"])
        qin = [qpose, b["last_pose"], b["qdt"].unsqueeze(-1)]
        if cfg.action_dim > 0:
            if "act" not in b:
                raise ValueError("W4-Action model requires 'act' in the batch")
            qin.append(b["act"])
        q = self.qtok(torch.cat(qin, -1))
        mask = b["hmask"]
        if cfg.kind == "transformer":
            seq = torch.cat([q.unsqueeze(1), tokens], 1)
            pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], 1)           # True = ignore
            h = self.enc(seq, src_key_padding_mask=pad)[:, 0]
        else:
            out, _ = self.gru(tokens * mask.unsqueeze(-1))
            n = mask.sum(1).clamp(min=1) - 1                                      # last valid (padding is at the end)
            hlast = out[torch.arange(len(n)), n]
            h = self.mix(torch.cat([hlast, q], -1))
        r_mu = self.mu(h)                                                         # standardised residual mean
        lv = self.lv(h).clamp(cfg.logvar_min, cfg.logvar_max)
        return {"r_mu": r_mu, "logvar": lv, "vis_logit": self.vis(h).squeeze(-1), "z": self.z(h)}

    # ---- raw-space helpers
    def mean_std(self, b: Dict[str, torch.Tensor], out: Optional[Dict[str, torch.Tensor]] = None):
        out = out or self(b)
        mean = b["last_x"] + out["r_mu"] * self.norm.r_sd
        std = torch.exp(0.5 * out["logvar"]) * self.norm.r_sd
        return mean, std, torch.sigmoid(out["vis_logit"])

    @torch.no_grad()
    def predict_np(self, w, batch: int = 2048):
        """w: ``Windows`` -> (mean (W,D), std (W,D), vis_prob (W,), z (W,d_latent)). PREDICTED quantities; never evidence."""
        self.eval()
        d = w.batch_dict()
        ms, ss, vs, zs = [], [], [], []
        for i in range(0, len(w), batch):
            bt = {k: torch.from_numpy(np.asarray(v[i:i + batch])) for k, v in d.items() if k not in ("tx", "tvis")}
            out = self(bt)
            m, s, v = self.mean_std(bt, out)
            ms.append(m.numpy()); ss.append(s.numpy()); vs.append(v.numpy()); zs.append(out["z"].numpy())
        return np.concatenate(ms), np.concatenate(ss), np.concatenate(vs), np.concatenate(zs)


def world_loss(model: WorldModel, b: Dict[str, torch.Tensor], vis_weight: float = 0.1):
    out = model(b)                                                  # through the wrapper when there is one: DDP synchronises gradients in this call
    inner = getattr(model, "module", model)                         # ... but the wrapper does not expose the model's own attributes (the normaliser)
    target_r = (b["tx"] - b["last_x"]) / inner.norm.r_sd
    nll = 0.5 * (out["logvar"] + (target_r - out["r_mu"]) ** 2 * torch.exp(-out["logvar"])).mean()
    vis = torch.nn.functional.binary_cross_entropy_with_logits(out["vis_logit"], b["tvis"].clamp(0, 1))
    mse = ((target_r - out["r_mu"]) ** 2).mean()
    # ``out["z"]`` (the ``d_latent`` read-out that ``predict_np`` returns) has no training target: it stays at its random initialisation and is NOT a learned
    # latent (LIMITATIONS; no shipped consumer reads it).  DDP requires every forward output that depends on parameters to take part in the loss (an output that
    # does not leaves the reducer waiting for gradients that never arrive), so ``z`` enters with weight exactly zero: the loss value is unchanged, its gradient is
    # an explicit zero, and no ``find_unused_parameters`` traversal is needed.
    keep_z = 0.0 * out["z"].sum()
    return nll + vis_weight * vis + keep_z, {"nll": nll.item(), "mse_std": mse.item(), "vis": vis.item()}
