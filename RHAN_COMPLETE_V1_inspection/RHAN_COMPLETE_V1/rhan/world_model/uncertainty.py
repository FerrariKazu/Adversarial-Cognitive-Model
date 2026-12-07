"""Predictive uncertainty for W4: ensembles, residual-scale calibration and validity diagnostics.

Three sources, kept separate: aleatoric (members' predicted variance), epistemic (disagreement between member means), and a
residual-based global scale fitted on CALIB windows.  "Valid" is never asserted here: ``uncertainty_validity`` returns the
numbers (interval coverage vs nominal, standardised-residual second moment, rank correlation between predicted spread and
realised error) and the tests/gates decide.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
from scipy.stats import norm, spearmanr

from ..core.errors import LeakageError
from ..core.provenance import SplitRole
from ..training import TrainConfig
from .data import Windows
from .predictor import PredictorConfig, WorldModel
from .training import train_world_model


class WorldEnsemble:
    def __init__(self, members: Sequence[WorldModel]):
        if len(members) < 2:
            raise ValueError("ensemble needs >= 2 members")
        self.members = list(members)

    def predict(self, w: Windows) -> Dict[str, np.ndarray]:
        outs = [m.predict_np(w) for m in self.members]
        means = np.stack([o[0] for o in outs])
        stds = np.stack([o[1] for o in outs])
        mean = means.mean(0)
        aleatoric_var = (stds ** 2).mean(0)
        epistemic_var = means.var(0)
        return {"mean": mean, "std": np.sqrt(aleatoric_var + epistemic_var), "aleatoric_std": np.sqrt(aleatoric_var),
                "epistemic_std": np.sqrt(epistemic_var), "vis": np.mean([o[2] for o in outs], 0),
                "z": np.mean([o[3] for o in outs], 0), "member_means": means}


def train_world_ensemble(w_tr: Windows, w_val: Windows, cfg: PredictorConfig, train_cfg: TrainConfig, run_dir: str | Path,
                         n_members: int = 4, **kw) -> WorldEnsemble:
    members = []
    for i in range(n_members):
        tc = dataclasses.replace(train_cfg, seed=train_cfg.seed + 7919 * (i + 1), stage_id=f"{train_cfg.stage_id}-m{i}")
        m, res = train_world_model(w_tr, w_val, cfg, tc, Path(run_dir) / f"member_{i}", **kw)
        if res.status != "DONE":
            raise RuntimeError(f"ensemble member {i} paused; resume to finish")
        members.append(m)
    return WorldEnsemble(members)


@dataclass
class ResidualScale:
    """Global multiplier s on predicted std so that E[((x-mu)/(s*std))^2] = 1 on CALIB windows (UNVALIDATED until checked on DEV/TEST)."""

    scale: float = 1.0
    fit_data_id: Optional[str] = None

    def fit(self, mean: np.ndarray, std: np.ndarray, target: np.ndarray, role: SplitRole, data_id: str) -> "ResidualScale":
        if role != SplitRole.CALIB:
            raise LeakageError("residual scale must be fitted on CALIB windows")
        z2 = ((target - mean) / np.maximum(std, 1e-9)) ** 2
        self.scale, self.fit_data_id = float(np.sqrt(z2.mean())), data_id
        return self

    def apply(self, std: np.ndarray) -> np.ndarray:
        return std * self.scale


def uncertainty_validity(mean: np.ndarray, std: np.ndarray, target: np.ndarray, level: float = 0.95) -> Dict[str, float]:
    z = (target - mean) / np.maximum(std, 1e-9)
    half = norm.ppf(0.5 + level / 2)
    err = np.sqrt(((target - mean) ** 2).mean(1))
    spread = std.mean(1)
    rho = float(spearmanr(spread, err).statistic) if len(err) > 2 else float("nan")
    return {"nominal_level": level, "coverage": float((np.abs(z) <= half).mean()), "z2_mean": float((z ** 2).mean()),
            "spread_error_spearman": rho}
