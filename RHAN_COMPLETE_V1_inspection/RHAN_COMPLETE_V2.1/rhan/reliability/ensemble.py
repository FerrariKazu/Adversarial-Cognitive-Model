"""Deep ensembles of semantic heads (members differ by seed and by data order).

Epistemic uncertainty = mutual information  H(mean_i p_i) - mean_i H(p_i);  aleatoric = mean_i H(p_i).
Heads share one frozen encoder, so this captures head-level (not encoder-level) disagreement — a stated limitation.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..perception.heads import HeadConfig, SemanticHead, train_semantic_head
from ..training import TrainConfig
from .metrics import entropy, softmax


class DeepEnsemble:
    def __init__(self, members: Sequence[SemanticHead]):
        if len(members) < 2:
            raise ValueError("an ensemble needs at least 2 members")
        self.members = list(members)

    @property
    def n_members(self) -> int:
        return len(self.members)

    def member_probs(self, x: np.ndarray, cond: Optional[np.ndarray] = None) -> np.ndarray:
        return np.stack([softmax(m.logits_np(x, cond)) for m in self.members])        # (M,N,C)

    def predict(self, x: np.ndarray, cond: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        P = self.member_probs(x, cond)
        mean = P.mean(0)
        aleatoric = entropy(P).mean(0)
        total = entropy(mean)
        return {"probs": mean, "logits": np.log(np.clip(mean, 1e-12, 1)), "epistemic": total - aleatoric, "aleatoric": aleatoric,
                "total_entropy": total, "member_probs": P}


def train_ensemble(x_tr, y_tr, x_val, y_val, head_cfg: HeadConfig, train_cfg: TrainConfig, run_dir: str | Path, n_members: int = 5,
                   cond_tr=None, cond_val=None, session=None, store=None) -> DeepEnsemble:
    members: List[SemanticHead] = []
    for i in range(n_members):
        cfg_i = dataclasses.replace(train_cfg, seed=train_cfg.seed + 1000 * (i + 1), stage_id=f"{train_cfg.stage_id}-m{i}")
        m, res = train_semantic_head(x_tr, y_tr, x_val, y_val, head_cfg, cfg_i, Path(run_dir) / f"member_{i}", cond_tr, cond_val,
                                     session=session, store=store)
        if res.status != "DONE":
            raise RuntimeError(f"ensemble member {i} paused; resume the stage to finish it (members train sequentially)")
        members.append(m)
    return DeepEnsemble(members)
