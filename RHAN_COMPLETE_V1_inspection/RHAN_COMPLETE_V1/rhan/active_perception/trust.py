"""Trust gate: how much a planner may rely on a world-model signal (here: predicted visibility of a candidate view).

"The planner must not exploit prediction errors" is enforced in two layers:
1. A PRIOR trust fitted on CALIB windows from the model's realised skill over the trivial predictor (the running mean of what was seen):
   ``tau0 = clip(1 - MAE_model / MAE_marginal, 0, 1)``.  A model that is no better than the marginal gets tau0 = 0 and the planner
   behaves exactly like its model-free counterpart.
2. An ONLINE update from the policy's own acquisitions in the current episode: after each acquisition the predicted value is compared with the
   realised one; trust shrinks when the model has been worse than the marginal predictor in this episode (distribution shift).  Online
   evidence can only LOWER trust below the CALIB prior, never raise it (one or two acquisitions are too few to certify a model), so a
   zero prior reduces the planner exactly to its model-free counterpart.
The planner uses ``vis_used = tau * predicted + (1 - tau) * marginal``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ..core.errors import LeakageError
from ..core.provenance import SplitRole


def _within_group_spearman(pred: np.ndarray, truth: np.ndarray, groups: np.ndarray) -> float:
    from scipy.stats import spearmanr
    rs = []
    for g in np.unique(groups):
        m = groups == g
        if m.sum() >= 3 and np.ptp(truth[m]) > 0 and np.ptp(pred[m]) > 0:
            rs.append(float(spearmanr(pred[m], truth[m]).statistic))
    return float(np.mean(rs)) if rs else 0.0


def fit_trust_prior(pred: np.ndarray, truth: np.ndarray, marginal: np.ndarray, role: SplitRole,
                    groups: Optional[np.ndarray] = None) -> float:
    """Prior trust in [0,1] from CALIB data: the MAE skill over the marginal predictor and, when ``groups`` (one id per candidate set,
    e.g. the anchor window) is given, the mean WITHIN-GROUP rank correlation — selection only needs the right ORDER of candidates, which
    a good average error does not guarantee.  The smaller of the two is used."""
    if role != SplitRole.CALIB:
        raise LeakageError("the trust prior is fitted on CALIB windows only")
    e_model = float(np.abs(np.asarray(pred) - np.asarray(truth)).mean())
    e_marg = float(np.abs(np.asarray(marginal) - np.asarray(truth)).mean())
    tau = float(np.clip(1.0 - e_model / max(e_marg, 1e-9), 0.0, 1.0))
    if groups is not None:
        tau = min(tau, float(np.clip(_within_group_spearman(np.asarray(pred), np.asarray(truth), np.asarray(groups)), 0.0, 1.0)))
    return tau


@dataclass
class TrustGate:
    prior_tau: float = 0.0
    prior_weight: float = 3.0            # pseudo-observations carried by the prior
    err_model: List[float] = field(default_factory=list)
    err_marg: List[float] = field(default_factory=list)

    def reset(self) -> None:
        self.err_model, self.err_marg = [], []

    def update(self, predicted: float, realised: float, marginal: float) -> None:
        self.err_model.append(abs(predicted - realised))
        self.err_marg.append(abs(marginal - realised))

    def tau(self) -> float:
        n = len(self.err_model)
        if n == 0:
            return float(np.clip(self.prior_tau, 0, 1))
        online = float(np.clip(1.0 - np.mean(self.err_model) / max(float(np.mean(self.err_marg)), 1e-9), 0.0, 1.0))
        w = n / (n + self.prior_weight)
        prior = float(np.clip(self.prior_tau, 0, 1))
        return float(np.clip(min(prior, (1 - w) * prior + w * online), 0, 1))     # online evidence can only LOWER trust
