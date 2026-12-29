from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class NoveltyResult:
    scores: np.ndarray
    threshold: float
    predictions: np.ndarray


def _as_2d(x: Any) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    return a


def cluster_disjoint_split(cluster_ids: Sequence[Any], test_size: float = 0.25, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Return train/test index arrays with no cluster shared between them."""
    clusters = np.asarray(cluster_ids)
    unique = np.unique(clusters)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n_test = max(1, int(round(len(unique) * test_size)))
    test_clusters = set(unique[:n_test].tolist())
    test_idx = np.where(np.isin(clusters, list(test_clusters)))[0]
    train_idx = np.where(~np.isin(clusters, list(test_clusters)))[0]
    return train_idx, test_idx


def auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    y = np.asarray(labels).astype(int)
    s = np.asarray(scores, dtype=float)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann-Whitney U
    u = 0.0
    for p in pos:
        u += np.sum(p > neg) + 0.5 * np.sum(p == neg)
    return float(u / (len(pos) * len(neg)))


def detection_rate_at_far(labels: Sequence[int], scores: Sequence[float], far: float = 0.05) -> float:
    y = np.asarray(labels).astype(int)
    s = np.asarray(scores, dtype=float)
    neg = s[y == 0]
    if len(neg) == 0:
        return float("nan")
    thr = np.quantile(neg, 1.0 - far)
    pred = (s >= thr).astype(int)
    pos = y == 1
    if pos.sum() == 0:
        return float("nan")
    return float(np.mean(pred[pos] == 1))


class NoveltyDetector:
    """k-nearest-neighbour distance novelty detector."""

    def __init__(self, k: int = 5, metric: str = "euclidean"):
        self.k = int(k)
        self.metric = metric
        self.train_features_: Optional[np.ndarray] = None

    def fit(self, train_features: Any) -> "NoveltyDetector":
        self.train_features_ = _as_2d(train_features)
        return self

    def score(self, features: Any) -> np.ndarray:
        if self.train_features_ is None:
            raise RuntimeError("NoveltyDetector must be fit first")
        x = _as_2d(features)
        tr = self.train_features_
        out = np.empty(len(x), dtype=float)
        for i, xi in enumerate(x):
            d = np.linalg.norm(tr - xi[None, :], axis=1)
            kk = min(self.k, len(tr))
            out[i] = float(np.mean(np.sort(d)[:kk]))
        return out

    def threshold_at_far(self, scores: Sequence[float], labels: Sequence[int], far: float = 0.05) -> float:
        s = np.asarray(scores, dtype=float)
        y = np.asarray(labels).astype(int)
        neg = s[y == 0]
        if len(neg) == 0:
            return float("inf")
        return float(np.quantile(neg, 1.0 - far))

    def evaluate(self, labels: Sequence[int], scores: Sequence[float], far: float = 0.05) -> Dict[str, float]:
        return {
            "auroc": auroc(labels, scores),
            "detection_rate_at_far": detection_rate_at_far(labels, scores, far),
            "far": float(far),
        }


def held_out_evaluation(detector: NoveltyDetector, train_features: Any, test_features: Any,
                       test_labels: Sequence[int], far: float = 0.05) -> Dict[str, float]:
    detector.fit(train_features)
    scores = detector.score(test_features)
    return detector.evaluate(test_labels, scores, far)

