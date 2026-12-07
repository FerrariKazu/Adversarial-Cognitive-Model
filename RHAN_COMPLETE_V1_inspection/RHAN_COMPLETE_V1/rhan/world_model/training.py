"""Training / evaluation entry points for W4 (resumable via StageTrainer) and result tables with cluster CIs."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from ..evaluation.stats import cluster_bootstrap_ci, paired_cluster_bootstrap_diff
from ..training import SessionManager, StageTrainer, TensorDictDataset, TrainConfig
from ..training import gpu
from ..training.spawn import ddp_spawnable
from ..training.trainer import TrainResult
from .data import Windows
from .predictor import PredictorConfig, WorldModel, world_loss


def _to_tensors(w: Windows) -> Dict[str, torch.Tensor]:
    return {k: torch.from_numpy(np.asarray(v)) for k, v in w.batch_dict().items()}


@ddp_spawnable
def train_world_model(w_tr: Windows, w_val: Windows, cfg: PredictorConfig, train_cfg: TrainConfig, run_dir: str | Path,
                      vis_weight: float = 0.1, session: Optional[SessionManager] = None, store=None) -> Tuple[WorldModel, TrainResult]:
    torch.manual_seed(train_cfg.seed)
    model = WorldModel(cfg)
    ttr = _to_tensors(w_tr)
    model.norm.fit(ttr["last_x"], ttr["tx"])
    ds = TensorDictDataset(**ttr)
    tva = _to_tensors(w_val)

    def loss_fn(m, b):
        return world_loss(m, b, vis_weight)

    def eval_fn(m):
        loss, met = world_loss(m, gpu.to_model_device(m, tva), vis_weight)
        return {"val_loss": float(loss), **{f"val_{k}": v for k, v in met.items()}}

    tr = StageTrainer(model, ds, loss_fn, train_cfg, run_dir, eval_fn=eval_fn, data_hash=ds.content_hash(), session=session, store=store)
    res = tr.fit()
    if res.status == "DONE":
        tr.load_best_weights()
    return model, res


def gaussian_nll(mean: np.ndarray, std: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Per-window mean over feature dims of the Gaussian NLL (nats)."""
    v = np.maximum(std, 1e-6) ** 2
    return (0.5 * (np.log(2 * np.pi * v) + (target - mean) ** 2 / v)).mean(1)


def evaluate_world_model(preds: Dict[str, Tuple[np.ndarray, np.ndarray]], w: Windows, reference: str = "persistence",
                         n_boot: int = 500, seed: int = 0) -> Dict[str, Dict]:
    """preds[name] = (mean, std). Per-window MSE and NLL with sequence-cluster CIs and paired differences vs ``reference``."""
    mse = {n: ((m - w.tx) ** 2).mean(1) for n, (m, s) in preds.items()}
    nll = {n: gaussian_nll(m, s, w.tx) for n, (m, s) in preds.items()}
    out: Dict[str, Dict] = {}
    for n in preds:
        out[n] = {"mse": cluster_bootstrap_ci(mse[n], w.seq, n_boot=n_boot, seed=seed).to_dict(),
                  "nll": cluster_bootstrap_ci(nll[n], w.seq, n_boot=n_boot, seed=seed).to_dict()}
        if n != reference and reference in preds:
            out[n]["mse_diff_vs_" + reference] = paired_cluster_bootstrap_diff(mse[n], mse[reference], w.seq, n_boot=n_boot, seed=seed).to_dict()
            out[n]["nll_diff_vs_" + reference] = paired_cluster_bootstrap_diff(nll[n], nll[reference], w.seq, n_boot=n_boot, seed=seed).to_dict()
    return out
