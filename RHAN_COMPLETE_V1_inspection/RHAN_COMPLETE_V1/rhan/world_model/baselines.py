"""Non-neural baselines every learned world model must beat on the SAME windows.

Each exposes ``predict(w: Windows) -> (mean, std)``; ``std`` is a homoscedastic per-dimension residual scale fitted on TRAIN windows
(so NLL is comparable with the learned models). Persistence assumes nothing changes; TemporalAverage averages the history;
RidgePose regresses the feature change on the pose change (a strong linear viewpoint model).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from .data import Windows


class _Scale:
    def fit_scale(self, w: Windows, mean: np.ndarray) -> None:
        self.sd = (w.tx - mean).std(0) + 1e-6

    def _std(self, n: int) -> np.ndarray:
        return np.broadcast_to(self.sd, (n, len(self.sd))).astype(np.float32)


class Persistence(_Scale):
    name = "persistence"

    def fit(self, w: Windows) -> "Persistence":
        self.fit_scale(w, w.last_x)
        return self

    def predict(self, w: Windows) -> Tuple[np.ndarray, np.ndarray]:
        return w.last_x.copy(), self._std(len(w))


class TemporalAverage(_Scale):
    name = "temporal_average"

    def __init__(self, k: int = 3):
        self.k = k

    def _mean(self, w: Windows) -> np.ndarray:
        m = w.hmask.astype(np.float32)
        # most recent k valid history entries (valid entries are left-aligned, ordered oldest->newest)
        n = m.sum(1).astype(int)
        out = np.zeros_like(w.last_x)
        for i in range(len(w)):
            lo = max(0, n[i] - self.k)
            out[i] = w.hx[i, lo:n[i]].mean(0)
        return out

    def fit(self, w: Windows) -> "TemporalAverage":
        self.fit_scale(w, self._mean(w))
        return self

    def predict(self, w: Windows):
        return self._mean(w), self._std(len(w))


class RidgePose(_Scale):
    """tx - last_x ~ ridge( [qpose-last_pose, qdt, last_pose, qpose, last_vis] )  (fitted on TRAIN windows)."""

    name = "ridge_pose"

    def __init__(self, l2: float = 1.0):
        self.l2 = l2

    @staticmethod
    def _X(w: Windows) -> np.ndarray:
        last_vis = np.array([w.hvis[i][w.hmask[i]][-1] for i in range(len(w))])
        return np.concatenate([w.qpose - w.last_pose, w.qdt[:, None], w.last_pose, w.qpose, last_vis[:, None]], 1).astype(np.float64)

    def fit(self, w: Windows) -> "RidgePose":
        X = self._X(w)
        self.mu, self.sd_x = X.mean(0), X.std(0) + 1e-9
        Z = np.concatenate([(X - self.mu) / self.sd_x, np.ones((len(X), 1))], 1)
        Y = (w.tx - w.last_x).astype(np.float64)
        A = Z.T @ Z + self.l2 * np.eye(Z.shape[1])
        A[-1, -1] -= self.l2                       # do not shrink the intercept
        self.W = np.linalg.solve(A, Z.T @ Y)
        self.fit_scale(w, self.predict(w)[0])
        return self

    def predict(self, w: Windows):
        Z = np.concatenate([(self._X(w) - self.mu) / self.sd_x, np.ones((len(w), 1))], 1)
        mean = (w.last_x + Z @ self.W).astype(np.float32)
        return mean, self._std(len(w)) if hasattr(self, "sd") else np.ones_like(mean)


class RidgeAction(_Scale):
    """W4-Action's linear competitor: tx - last_x ~ ridge( [net action, qdt, last_pose, last_vis] ) (the query pose is NOT an input, as for the model)."""

    name = "ridge_action"

    def __init__(self, l2: float = 1.0):
        self.l2 = l2

    @staticmethod
    def _X(w: Windows) -> np.ndarray:
        if w.act is None:
            raise ValueError("RidgeAction needs windows built with actions")
        last_vis = np.array([w.hvis[i][w.hmask[i]][-1] for i in range(len(w))])
        return np.concatenate([w.act, w.qdt[:, None], w.last_pose, last_vis[:, None]], 1).astype(np.float64)

    def fit(self, w: Windows) -> "RidgeAction":
        X = self._X(w)
        self.mu, self.sd_x = X.mean(0), X.std(0) + 1e-9
        Z = np.concatenate([(X - self.mu) / self.sd_x, np.ones((len(X), 1))], 1)
        A = Z.T @ Z + self.l2 * np.eye(Z.shape[1])
        A[-1, -1] -= self.l2
        self.W = np.linalg.solve(A, Z.T @ (w.tx - w.last_x).astype(np.float64))
        self.fit_scale(w, self.predict(w)[0])
        return self

    def predict(self, w: Windows):
        Z = np.concatenate([(self._X(w) - self.mu) / self.sd_x, np.ones((len(w), 1))], 1)
        mean = (w.last_x + Z @ self.W).astype(np.float32)
        return mean, self._std(len(w)) if hasattr(self, "sd") else np.ones_like(mean)
