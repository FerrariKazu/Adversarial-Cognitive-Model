"""Learned (amortised) expected-information head for candidate observations.

Predicts the REALISED entropy reduction of the integrated belief from cheap state descriptors, so planners can score many candidate
views without Monte-Carlo integration.  Trained on TRAIN windows whose targets use the true next observation
(``rollout.realised_entropy_reduction``); evaluated on DEV/TEST by rank correlation with the realised value.  It is a regression
helper, UNVALIDATED, and the planner treats it as one signal among several (see W5).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.errors import LeakageError
from ..core.provenance import SplitRole

EIG_FEATURES = ("belief_entropy", "n_eff", "p_top", "pred_visibility", "pred_sigma_mean", "pred_epistemic_mean", "pose_dist_last",
                "pose_dist_nearest", "dt")


def eig_features(belief: np.ndarray, n_eff: float, pred_visibility: float, pred_sigma_mean: float, pred_epistemic_mean: float,
                 query_pose: np.ndarray, observed_poses: np.ndarray, dt: float) -> np.ndarray:
    p = np.clip(belief, 1e-12, 1)
    d = np.linalg.norm(observed_poses - query_pose[None], axis=1)
    return np.array([-(p * np.log(p)).sum(), n_eff, float(belief.max()), pred_visibility, pred_sigma_mean, pred_epistemic_mean,
                     float(d[-1]), float(d.min()), dt], np.float64)


def _expand(X: np.ndarray) -> np.ndarray:
    return np.concatenate([X, X ** 2, X[:, :1] * X[:, 3:4], X[:, 2:3] * X[:, 7:8]], 1)


@dataclass
class EIGHead:
    mu: np.ndarray
    sd: np.ndarray
    w: np.ndarray
    fit_n: int

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = (_expand(np.asarray(X, float)) - self.mu) / self.sd
        return Z @ self.w[:-1] + self.w[-1]


def fit_eig_head(X: np.ndarray, y: np.ndarray, role: SplitRole, l2: float = 3.0) -> EIGHead:
    if role != SplitRole.TRAIN:
        raise LeakageError("the EIG head is fitted on TRAIN-role windows only")
    E = _expand(np.asarray(X, float))
    mu, sd = E.mean(0), E.std(0) + 1e-9
    Z = np.concatenate([(E - mu) / sd, np.ones((len(E), 1))], 1)
    A = Z.T @ Z + l2 * np.eye(Z.shape[1])
    A[-1, -1] -= l2
    return EIGHead(mu, sd, np.linalg.solve(A, Z.T @ np.asarray(y, float)), len(E))
