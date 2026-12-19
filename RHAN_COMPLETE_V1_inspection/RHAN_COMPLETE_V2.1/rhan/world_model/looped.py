"""WP06: weight-tied looped world model with per-sample multi-exit selection.

A ``LoopedPredictor`` applies ONE shared transformer block ``n_loops`` times and reads a shared output head at
every iteration (multi-exit).  The parameter count is therefore independent of ``n_loops``.  Exit selection is
per sample: ``ExitPolicy.select`` receives the list of exit dicts (each entry has shape ``(B, ...)``) and returns
a LongTensor of shape ``(B,)`` with the exit index for every sample, so a sample's outputs do not depend on the
other samples in its batch.  Uncertainty is computed per sample from the exit's predicted std.

Storage is a plain ``state_dict`` plus the config JSON (``ModelSet`` format, ``predictor_kind='looped'``), loaded
with ``torch.load(..., weights_only=True)``.  No pickled modules are written.  No real-data runs are performed
here; tests use synthetic tensors only.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from ..core.config import BaseConfig
from ..core.errors import ConfigError
from ..training import StageTrainer, TensorDictDataset, TrainConfig
from ..training import gpu
from ..training.spawn import ddp_spawnable
from .data import Windows
from .predictor import PredictorConfig, _Normalizer


class ExitPolicy:
    """Protocol-like base: per-sample exit selection from a sequence of exit dicts (tensors batch-first)."""

    def select(self, exits: Sequence[Mapping[str, Any]]) -> torch.Tensor:
        raise NotImplementedError


class FixedDepthExit(ExitPolicy):
    """Use the same exit for every sample; ``depth`` is 1-based and clamped to the available exits."""

    def __init__(self, depth: int):
        if int(depth) < 1:
            raise ConfigError("FixedDepthExit depth must be >= 1")
        self.depth = int(depth)

    def select(self, exits: Sequence[Mapping[str, Any]]) -> torch.Tensor:
        ref = exits[0]["r_mu"]
        idx = min(self.depth - 1, len(exits) - 1)
        return torch.full((ref.shape[0],), idx, dtype=torch.long, device=ref.device)


class UncertaintyExit(ExitPolicy):
    """First exit whose per-sample uncertainty is <= threshold, else the last exit.

    ``threshold`` is required (it is the caller's gate number, no default is provided).
    """

    def __init__(self, threshold: float):
        threshold = float(threshold)
        if not np.isfinite(threshold) or threshold <= 0.0:
            raise ConfigError("UncertaintyExit threshold must be a finite number > 0")
        self.threshold = threshold

    def select(self, exits: Sequence[Mapping[str, Any]]) -> torch.Tensor:
        unc = [torch.as_tensor(e["uncertainty"]) for e in exits]
        ref = unc[0]
        if ref.ndim != 1:
            raise ConfigError("UncertaintyExit needs per-sample uncertainty of shape (B,)")
        B = ref.shape[0]
        chosen = torch.full((B,), len(exits) - 1, dtype=torch.long, device=ref.device)
        decided = torch.zeros(B, dtype=torch.bool, device=ref.device)
        for i, u in enumerate(unc):
            take = (u <= self.threshold) & (~decided)
            chosen = torch.where(take, torch.full_like(chosen, i), chosen)
            decided = decided | take
        return chosen


@dataclass(frozen=True)
class LoopedPredictorConfig(PredictorConfig):
    n_loops: int = 3
    weight_scheme: str = "uniform"          # uniform | linear
    exit_policy: str = "fixed"              # fixed | uncertainty
    exit_depth: int = 1
    exit_threshold: Optional[float] = None  # required when exit_policy == "uncertainty"

    def validate(self) -> None:
        if self.kind != "transformer":
            raise ConfigError("LoopedPredictor supports kind='transformer' only (the GRU variant is not implemented)")
        if int(self.n_loops) < 1:
            raise ConfigError("n_loops must be >= 1")
        if self.weight_scheme not in ("uniform", "linear"):
            raise ConfigError("weight_scheme must be uniform or linear")
        if self.exit_policy not in ("fixed", "uncertainty"):
            raise ConfigError("exit_policy must be fixed or uncertainty")
        if int(self.exit_depth) < 1:
            raise ConfigError("exit_depth must be >= 1")
        if self.exit_policy == "uncertainty":
            if self.exit_threshold is None:
                raise ConfigError("exit_policy='uncertainty' requires explicit exit_threshold (no default gate number)")
            if not np.isfinite(float(self.exit_threshold)) or float(self.exit_threshold) <= 0.0:
                raise ConfigError("exit_threshold must be a finite number > 0")


def _policy_from_config(cfg: LoopedPredictorConfig) -> ExitPolicy:
    if cfg.exit_policy == "fixed":
        return FixedDepthExit(cfg.exit_depth)
    return UncertaintyExit(float(cfg.exit_threshold))  # validated above


class _LoopBlock(nn.Module):
    """One shared transformer block applied repeatedly to the (query + history) sequence."""

    def __init__(self, cfg: LoopedPredictorConfig):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.n_heads, 2 * cfg.d_model, cfg.dropout,
                                               batch_first=True, norm_first=True)

    def forward(self, seq: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        return self.layer(seq, src_key_padding_mask=pad)


class LoopedPredictor(nn.Module):
    """Sibling ``nn.Module`` (not a ``WorldModel`` subclass) with the same prediction contract."""

    def __init__(self, cfg: LoopedPredictorConfig, exit_policy: Optional[ExitPolicy] = None):
        super().__init__()
        if not isinstance(cfg, LoopedPredictorConfig):
            raise ConfigError("LoopedPredictor needs a LoopedPredictorConfig")
        self.cfg = cfg
        self.exit_policy = exit_policy if exit_policy is not None else _policy_from_config(cfg)
        self.norm = _Normalizer(cfg.feat_dim)
        tok_in = cfg.feat_dim + cfg.pose_dim + 2
        q_in = cfg.pose_dim * 2 + 1 + cfg.action_dim
        self.tok = nn.Linear(tok_in, cfg.d_model)
        self.qtok = nn.Linear(q_in, cfg.d_model)
        self.block = _LoopBlock(cfg)
        self.z = nn.Linear(cfg.d_model, cfg.d_latent)
        self.mu = nn.Linear(cfg.d_model, cfg.feat_dim)
        self.lv = nn.Linear(cfg.d_model, cfg.feat_dim)
        self.vis = nn.Linear(cfg.d_model, 1)
        nn.init.zeros_(self.mu.weight)
        nn.init.zeros_(self.mu.bias)
        nn.init.zeros_(self.lv.weight)
        nn.init.zeros_(self.lv.bias)

    def forward(self, b: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        if float(self.norm.fitted) == 0.0:
            raise RuntimeError("LoopedPredictor.norm must be fitted on TRAIN windows first")
        cfg = self.cfg
        hx = (b["hx"] - self.norm.x_mu) / self.norm.x_sd
        tokens = self.tok(torch.cat([hx, b["hpose"], b["hvis"].unsqueeze(-1), b["hdt"].unsqueeze(-1)], -1))
        qpose = b["qpose"] if cfg.use_query_pose else torch.zeros_like(b["qpose"])
        qin = [qpose, b["last_pose"], b["qdt"].unsqueeze(-1)]
        if cfg.action_dim > 0:
            if "act" not in b:
                raise ValueError("action-conditioned LoopedPredictor requires 'act' in the batch")
            qin.append(b["act"])
        q = self.qtok(torch.cat(qin, -1))
        mask = b["hmask"]
        pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], 1)           # True = ignore
        seq = torch.cat([q.unsqueeze(1), tokens], 1)
        exits = []
        for _ in range(int(cfg.n_loops)):
            seq = self.block(seq, pad)
            h = seq[:, 0]
            r_mu = self.mu(h)
            lv = self.lv(h).clamp(cfg.logvar_min, cfg.logvar_max)
            vis_logit = self.vis(h).squeeze(-1)
            z = self.z(h)
            uncertainty = torch.exp(0.5 * lv).mean(-1)                      # per sample (B,)
            exits.append({"r_mu": r_mu, "logvar": lv, "vis_logit": vis_logit, "z": z, "uncertainty": uncertainty})
        idx = torch.as_tensor(self.exit_policy.select(exits), dtype=torch.long, device=exits[0]["r_mu"].device).reshape(-1)
        B = exits[0]["r_mu"].shape[0]
        if idx.shape[0] != B:
            raise ConfigError(f"ExitPolicy returned {idx.shape[0]} indices for batch size {B}")
        idx = idx.clamp(0, len(exits) - 1)
        out: Dict[str, Any] = {}
        for key in ("r_mu", "logvar", "vis_logit", "z"):
            stacked = torch.stack([e[key] for e in exits], 0)
            view = (1, B) + (1,) * (stacked.ndim - 2)
            gather_idx = idx.reshape(view).expand(1, B, *stacked.shape[2:])
            out[key] = torch.gather(stacked, 0, gather_idx).squeeze(0)
        out["exit_index"] = idx
        out["exits"] = exits
        return out

    def mean_std(self, b: Dict[str, torch.Tensor], out: Optional[Dict[str, Any]] = None):
        out = out or self(b)
        mean = b["last_x"] + out["r_mu"] * self.norm.r_sd
        std = torch.exp(0.5 * out["logvar"]) * self.norm.r_sd
        return mean, std, torch.sigmoid(out["vis_logit"])

    @torch.no_grad()
    def predict_np(self, w: Windows, batch: int = 2048):
        """w: Windows -> (mean (W,D), std (W,D), vis_prob (W,), z (W,d_latent)). PREDICTED quantities only."""
        self.eval()
        d = w.batch_dict()
        ms, ss, vs, zs = [], [], [], []
        for i in range(0, len(w), batch):
            bt = {k: torch.from_numpy(np.asarray(v[i:i + batch])) for k, v in d.items() if k not in ("tx", "tvis")}
            out = self(bt)
            m, s, v = self.mean_std(bt, out)
            ms.append(m.numpy()); ss.append(s.numpy()); vs.append(v.numpy()); zs.append(out["z"].numpy())
        return np.concatenate(ms), np.concatenate(ss), np.concatenate(vs), np.concatenate(zs)


def looped_world_loss(model: LoopedPredictor, b: Dict[str, torch.Tensor], vis_weight: float = 0.1,
                      weight_scheme: Optional[str] = None):
    """Weighted sum over all exits.  ``exit_index`` in the returned metrics is the batch mean of the selected exit."""
    out = model(b)
    inner = getattr(model, "module", model)
    target_r = (b["tx"] - b["last_x"]) / inner.norm.r_sd
    exits = out["exits"]
    T = len(exits)
    scheme = weight_scheme or inner.cfg.weight_scheme
    if scheme == "uniform":
        weights = [1.0 / T] * T
    elif scheme == "linear":
        s = T * (T + 1) / 2.0
        weights = [(i + 1) / s for i in range(T)]
    else:
        raise ConfigError(f"unknown weight_scheme {scheme!r}")
    total = None
    metrics: Dict[str, Any] = {}
    for i, e in enumerate(exits):
        nll = 0.5 * (e["logvar"] + (target_r - e["r_mu"]) ** 2 * torch.exp(-e["logvar"])).mean()
        vis = torch.nn.functional.binary_cross_entropy_with_logits(e["vis_logit"], b["tvis"].clamp(0, 1))
        mse = ((target_r - e["r_mu"]) ** 2).mean()
        keep_z = 0.0 * e["z"].sum()
        li = nll + vis_weight * vis + keep_z
        total = li * weights[i] if total is None else total + li * weights[i]
        metrics[f"nll_exit_{i}"] = float(nll.detach())
        metrics[f"mse_exit_{i}"] = float(mse.detach())
        metrics[f"vis_exit_{i}"] = float(vis.detach())
    assert total is not None
    metrics["exit_index"] = float(out["exit_index"].detach().float().mean())
    return total, metrics


@ddp_spawnable
def train_looped_predictor(w_tr: Windows, w_val: Windows, cfg: LoopedPredictorConfig, train_cfg: TrainConfig,
                           run_dir: str | Path, vis_weight: float = 0.1, session=None, store=None) -> Tuple[LoopedPredictor, Any]:
    torch.manual_seed(train_cfg.seed)
    model = LoopedPredictor(cfg)
    ttr = {k: torch.from_numpy(np.asarray(v)) for k, v in w_tr.batch_dict().items()}
    model.norm.fit(ttr["last_x"], ttr["tx"])
    ds = TensorDictDataset(**ttr)
    tva = {k: torch.from_numpy(np.asarray(v)) for k, v in w_val.batch_dict().items()}

    def loss_fn(m, b):
        return looped_world_loss(m, b, vis_weight)

    def eval_fn(m):
        loss, met = looped_world_loss(m, gpu.to_model_device(m, tva), vis_weight)
        return {"val_loss": float(loss), **{f"val_{k}": v for k, v in met.items()}}

    tr = StageTrainer(model, ds, loss_fn, train_cfg, run_dir, eval_fn=eval_fn, data_hash=ds.content_hash(),
                      session=session, store=store)
    res = tr.fit()
    if res.status == "DONE":
        tr.load_best_weights()
    return model, res
